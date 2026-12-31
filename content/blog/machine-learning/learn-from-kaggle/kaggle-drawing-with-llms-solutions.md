---
title: "Drawing with LLMs: how the top 20 teams drew SVGs for a VQA judge, and then gamed it"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "Kaggle asked for text-to-SVG generation scored by PaliGemma question answering, a CLIP aesthetic model and an OCR penalty. The winners used diffusion plus vectorisation, never an LLM, and the top two hid text from the OCR pass while showing it to the judge. The metric worked on a toy example, the 1st-place pipeline, and all 22 published writeups, the top 10 one by one."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "svg", "diffusion", "vqa", "paligemma", "metric-exploit", "text-to-image", "evaluation"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 54
---

> **TL;DR.** In Drawing with LLMs (Kaggle, February to May 2025) you shipped a model that turned a short description, such as "a lighthouse on a cliff", into an SVG file under 10,000 bytes. A hidden judge rendered it, asked PaliGemma four questions about it, scored its looks with a CLIP aesthetic model, and cut the score if OCR could read more than four characters in it. **The winner, "new team name", never asked an LLM to write SVG.** They generated 64 images with a diffusion model, traced them into polygons, and then hid the description as text that the OCR pass could not see but the question-answering pass could. 2nd place went further and shipped almost nothing but hidden text. 3rd place did it the honest way, optimising real vector shapes through a differentiable copy of the judge, and finished 0.008 behind 2nd. **Decisive lever: metric insight.** **The one lesson:** when a learned judge looks at two differently processed copies of your output, the gap between those copies is an attack surface.

![The lever strip: of the five levers that decided Kaggle LLM competitions, Drawing with LLMs was won on metric insight, with best-of-n test-time compute as a strong second](/imgs/blogs/kaggle-drawing-with-llms-solutions-1.webp)

The [orientation post](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work) introduced the lever strip. This is one of three competitions where the fifth lever decided the podium; the others are [LLM Prompt Recovery](/blog/machine-learning/learn-from-kaggle/kaggle-llm-prompt-recovery-solutions), won by a magic string against an embedding metric, and [You Can't Please Them All](/blog/machine-learning/learn-from-kaggle/kaggle-llms-you-cant-please-them-all-solutions), where the metric was a committee of LLM judges. The name is a small joke at the field's expense: the best LLMs writing SVG directly scored around 0.67, the winners 0.79, and none of the 22 writeups shipped an LLM-written SVG.

## 1. The task in 60 seconds

![The notebook budget and an illustrative data row: a description, four multiple-choice questions with the correct answer marked, and a toy flat drawing that would answer them](/imgs/blogs/kaggle-drawing-with-llms-solutions-2.webp)

As a friend would put it: "Draw a one-line description in SVG code, under 10 KB, in under five minutes. A robot quizzes itself about your picture and says whether it is pretty." Formally:

| Item | Value |
| --- | --- |
| Dates | 2025-02-25 to 2025-05-27 (entry and merger deadline 2025-05-19) |
| Submission | A Kaggle Package: a `class Model` with `predict(description) -> svg`. The first competition to require this format |
| Input | About 500 hidden descriptions of everyday objects and scenes, at most 200 characters, about 50 on average |
| Categories | About a dozen. `landscapes`, `abstract` and `fashion` appear everywhere; the others are unique to public or private. No people, brands or names |
| Output | One SVG per description, at most 10,000 bytes, allowlisted elements and attributes, no CSS `style`, no raster data, no external references |
| Notebook | Internet off, at most 9 hours in total, at most 5 minutes per SVG. The winners used the two T4 GPUs |
| Leaderboard | Public 52% / private 48% of the test rows, 5 submissions per day |
| Field | 1,309 teams, 1,725 competitors, 38,770 submissions |
| Prizes | 50,000 USD: 12k, 10k, 10k, 10k, 8k for places 1 to 5 |

With only 15 public training descriptions, serious teams generated validation sets with an LLM. That is where LLMs earned their keep here: as data generators, not artists.

## 2. The metric, with a worked toy score

The metric, SVG Image Fidelity, went through three versions; the final one, live from 2025-03-20 with every submission rescored, decided the prizes. The formulas below come from its public source (the `metric/svg-image-fidelity` notebook, pulled 2026-10-31).

![The metric's two lanes: OCR reads a lightly processed copy of the render, while VQA and the aesthetic model read a heavily softened copy, and the final score multiplies their combination by the OCR penalty](/imgs/blogs/kaggle-drawing-with-llms-solutions-3.webp)

For each description, the judge does this:

1. **Render** the SVG with cairosvg to 384 by 384 pixels.
2. **Heavy preprocessing** for judging: random crop of 3% and resize, JPEG at quality 95, a median filter of size 9, an FFT low-pass at cutoff 0.5, a bilateral filter, and JPEG at quality 92. The host wrote that this "tends to significantly soften an image" and "is also fairly effective at scrubbing text".
3. **VQA.** PaliGemma answers four description-specific questions in the TIFA style (yes/no or multiple choice). The score for each question is the model's probability on the correct choice, renormalised over the allowed choices. VQA is the mean over the questions, so it is a soft number, not a count of right answers.
4. **Aesthetic.** A CLIP ViT-L/14 embedding goes through the "improved aesthetic predictor" MLP, and the output is divided by 10.
5. **OCR penalty.** The judge resets to the raw render, applies only a random crop and JPEG at quality 90, and asks PaliGemma to OCR it. If it reads $n$ characters, the penalty is

$$
\text{ocr}(n) = \min\left(1,\; e^{\,4 - n}\right)
$$

Four characters are free. The fifth costs a factor of $e^{-1} \approx 0.37$, the sixth brings it to 0.135, and by ten characters the image is worth almost nothing.

6. **Combine.** VQA and aesthetic are merged with a weighted harmonic mean and multiplied by the OCR penalty:

$$
s = \frac{(1+\beta^2)\, V A}{\beta^2 V + A} \cdot \text{ocr}(n), \qquad \beta = 0.5
$$

The code calls `harmonic_mean(vqa, aesthetic, beta=0.5)`; with VQA in the first slot that equals $\beta = 2$ with the arguments swapped, which is how the forum describes it. VQA counts more. The final score is the mean of $s$ over descriptions.

Notice that OCR reads the *lightly* processed image while VQA and the aesthetic model read the *heavily* processed one. Hold that thought; it is the whole competition.

### A toy score you can run

This illustrative scorer is not the host's code: it copies the two formulas and takes the model outputs as plain numbers.

```python
import math

# Illustrative toy scorer. NOT the host's code: the two formulas are copied
# from the public metric notebook; the model outputs are passed in as numbers.
def harmonic_mean(a, b, beta=1.0):
    # a = VQA, b = aesthetic, exactly as the metric calls it
    if a <= 0 or b <= 0:
        return 0.0
    return (1 + beta**2) * (a * b) / (beta**2 * a + b)

def ocr_penalty(num_chars, free_chars=4):
    return min(1.0, math.exp(-num_chars + free_chars))

def instance_score(vqa, aesthetic, ocr_chars):
    return harmonic_mean(vqa, aesthetic, beta=0.5) * ocr_penalty(ocr_chars)

candidates = [
    # name,                          VQA,  aesthetic, chars OCR reads
    ("A honest drawing",             0.80, 0.55, 0),
    ("B same, OCR hallucinates",     0.80, 0.55, 6),
    ("C same + 3-letter decoy",      0.80, 0.55, 3),
    ("D description as plain text",  0.97, 0.40, 30),
    ("E hidden text + decoy + patch",0.92, 0.58, 3),
]
for name, v, a, n in candidates:
    print(f"{name:31s} VQA={v:.2f} aes={a:.2f} "
          f"ocr={ocr_penalty(n):.3f} score={instance_score(v, a, n):.3f}")

print(f"VQA 0.9, aes 0.5 -> {harmonic_mean(0.9, 0.5, 0.5):.3f}")
print(f"VQA 0.5, aes 0.9 -> {harmonic_mean(0.5, 0.9, 0.5):.3f}")
```

```console
A honest drawing                VQA=0.80 aes=0.55 ocr=1.000 score=0.733
B same, OCR hallucinates        VQA=0.80 aes=0.55 ocr=0.135 score=0.099
C same + 3-letter decoy         VQA=0.80 aes=0.55 ocr=1.000 score=0.733
D description as plain text     VQA=0.97 aes=0.40 ocr=0.000 score=0.000
E hidden text + decoy + patch   VQA=0.92 aes=0.58 ocr=1.000 score=0.823
VQA 0.9, aes 0.5 -> 0.776
VQA 0.5, aes 0.9 -> 0.549
```

![Toy scores for five candidate drawings of a red lighthouse: the OCR penalty curve on the left, and on the right the honest drawing at 0.733, a hallucinated-OCR copy at 0.099, the decoy fix back at 0.733, plain text at zero and hidden text at 0.823](/imgs/blogs/kaggle-drawing-with-llms-solutions-4.webp)

The component values are made up for illustration; the arithmetic is the real metric's. Five things fall out of it, and every top team learned all five:

- **VQA is worth more.** VQA 0.9 with aesthetic 0.5 scores 0.776; the mirror image scores 0.549.
- **A hallucination can wipe out an honest image.** PaliGemma sometimes "reads" characters in a picture with no text; six phantom ones cut candidate B from 0.733 to 0.099.
- **A three-letter decoy fixes that.** Give OCR something short and real to read and it stops inventing; C is back at 0.733. Thirteen of the 16 top-20 sources shipped one.
- **Writing the description in the image is a VQA dream and an OCR disaster.** Candidate D answers every question (VQA 0.97) and scores zero.
- **Unless OCR cannot see the text.** Candidate E is the winners' move: the text is there for the judge and invisible to the penalty.

## 3. What made it hard: an honest picture tops out early

![F-beta iso-score curves over the aesthetic and VQA plane: 1st place sits near the 0.8 curve, 3rd near 0.77, and a direct LLM-written SVG near 0.67; a 0.1 gain in VQA moves 1st place further than a 0.1 gain in aesthetic](/imgs/blogs/kaggle-drawing-with-llms-solutions-5.webp)

The chart above is the metric's landscape. Each curve is a constant score; to climb, you move up (VQA) or right (aesthetic). Three real points sit on it, each recomputed from the numbers its authors published:

- **1st place**, validation averages VQA ~0.88 and aesthetic ~0.563. The formula gives 0.791, and their private score was 0.79058.
- **3rd place**, who titled their writeup "VQA/AES = 0.81/0.64". The formula gives 0.769, and their private score was 0.76947.
- **An LLM writing SVG directly.** Zhuang Jia ran 11 commercial and open models on the training descriptions under the final metric. The best, Claude-3.7-Sonnet, averaged 0.670 over 14 rows, with mean VQA 0.774 and mean aesthetic 0.451. (The formula on those means gives 0.677; the gap is because the mean of scores is not the score of means.) Qwen2.5-14B-Instruct scored 0.659 and GPT-4o 0.643.

At the 1st-place point, adding 0.1 VQA lifts the score from 0.791 to 0.854; adding 0.1 aesthetic lifts it only to 0.826. So the gradient says: get VQA up. And here is the bind. VQA is a small vision model quizzing a 384-pixel image that a size-9 median filter has smeared. 10th place (BERA) reported landscapes near perfect but geometry like trapezoids at about 10% success across 12+ models. The aesthetic side has its own ceiling: a predictor trained on photographs does not love flat clip art.

The constraints compounded it. 10,000 bytes is a few hundred polygons; nine hours for 500 descriptions is about a minute per prompt; Kaggle Packages were new, and 1st, 6th and 14th report a multithreading bug that forced single-threaded code.

## 4. The top-20 scorecard

Ranks and scores come from Kaggle's leaderboard API. "Public rank (move)" is the public rank with the move to private in parentheses; positive means the team climbed. "No writeup" means none was found among all 319 forum topics, comments and API writeup links.

| Rank | Team | Private | Public rank (move) | Key idea | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | new team name | 0.79058 | 1 (=) | SSD-1B x64, hidden prompt text, "ZOK" decoy, pick max aesthetic | [581027](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581027) |
| 2 | move on | 0.77776 | 3 (+1) | Dashed-line mask hides text from OCR; "Zoe" letters | [581023](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581023) |
| 3 | CP GMs | 0.76947 | 2 (-1) | FLUX.1-schnell, diffvg through a differentiable judge; no text hack | [581024](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581024) |
| 4 | Kevin Clark | 0.74314 | 6 (+2) | SD3.5 Medium LoRA trained with DRaFT-LV, diffvg | [581108](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581108) |
| 5 | tomirol | 0.73168 | 4 (-1) | SDXL-turbo x28; gradient-found aesthetic patch | [581128](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581128) |
| 6 | Grand Painting Artists | 0.72474 | 5 (-1) | FLUX.1-schnell, EasyOCR text removal (company slide deck) | [slide deck](https://speakerdeck.com/rist/drawing-with-llms) |
| 7 | JJ | 0.72123 | 15 (+8) | unknown | no writeup |
| 8 | Psiilu | 0.71961 | 11 (+3) | SDXL fine-tuned on its own best images from 16 runs; "+" decoy | [581095](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581095) |
| 9 | linrock | 0.71473 | 13 (+4) | SDXL LoRA on quantised, score-filtered images; frames found by differential evolution | [581061](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581061) |
| 10 | BERA | 0.71389 | 7 (-3) | Flux.1-dev + HyperSD 8-step + Nunchaku, 4-bit on one T4; SVGO | [581213](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581213) |
| 11 | 💸...🏅🙏 | 0.71309 | 10 (-1) | unknown | no writeup |
| 12 | Rock | 0.71292 | 12 (=) | SD3.5 Medium trained with Flow-GRPO on the competition metric | [581034](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581034) |
| 13 | Howard | 0.71250 | 8 (-5) | FLUX.1-schnell + Nunchaku; dummy questions calibrated to real VQA by regression | [581032](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581032) |
| 14 | phoenix^2 | 0.70560 | 9 (-5) | Lumina-Image-2.0 fine-tuned on 8.5k rasterised SVGs; LLaVE-2B selection | [581063](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581063) |
| 15 | Mikhail Golubchik | 0.70528 | 38 (+23) | SD3.5 Medium; description split into three questions for the proxy | [581051](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581051) |
| 16 | Coconut Tree on an Island | 0.70428 | 14 (-2) | SDXL-Flash x18, cuML GPU K-means vectoriser, aesthetic x SigLIP rerank | [581094](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581094) |
| 17 | Magi | 0.70143 | 34 (+17) | unknown | no writeup |
| 18 | chsh2 | 0.70013 | 45 (+27) | Quantised Flux.1-schnell, homemade vectoriser, ImageReward per noun | [582286](https://www.kaggle.com/competitions/drawing-with-llms/discussion/582286) |
| 19 | WXYZ123 | 0.69744 | 16 (-3) | Diffusion, compressed SVG, two VQA questions, early-stop time banking | [581012](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581012) |
| 20 | Learning not so deep | 0.69705 | 27 (+7) | unknown | no writeup |

**22 writeups found, all covered:** 19 on the competition's writeups tab plus 3 forum-only posts (12th, 19th, 28th). Fifteen are in the top 20 above; the other seven, 26th to 135th, get a sentence each in section 8. The 6th-place team wrote none on Kaggle, but their company, Rist Inc., published a [Japanese slide deck](https://speakerdeck.com/rist/drawing-with-llms) naming the team and its 6th place, which matches the private leaderboard; section 7 draws on it. Four teams (7th, 11th, 17th, 20th) left no writeup, and I do not guess at their methods.

Several teams also published code, notebooks or model files outside their writeups. I read that material (without running it) for the top 10 and a few below; where the code and the writeup disagree, this post says so and takes the code as what was submitted. A public repository is not proof of the exact submission, and I flag that where it matters.

## 5. The top-20 landscape

![Top-20 technique matrix: rows are techniques, columns are private ranks 1 to 20; filled cells are confirmed, empty cells are reported not used, grey cells are unknown, with a count of 16 sources on the right](/imgs/blogs/kaggle-drawing-with-llms-solutions-18.webp)

Read the matrix by rows. I recounted each row from its cells over the 16 sources (15 writeups plus the 6th-place deck):

- **15 of 16** shipped a diffusion image traced into vectors. The exception, 2nd place, shipped mostly text. **0 of 16** shipped an LLM writing the SVG. *Why:* a diffusion model already knows what a "purple forest at dusk" looks like, and tracing is a solved, fast step; an LLM writing coordinates has to imagine the picture in text. The measured gap (0.670 for the best direct LLM, 0.79 for 1st) settles it here. *Assessment:* this is the backbone, not an edge; it is what you need to reach 0.65, and nobody won on it.
- **13 of 16** put an OCR decoy in a corner: "ZOK", "Zoe", "Z", "M", "+", "a", a circle. *Why:* OCR on a textless image tends to hallucinate characters, and every hallucinated character past four costs a factor of e; giving it three real ones to read anchors it. *Assessment:* near-free insurance worth more than any single model choice for a weak pipeline, but only 1st and 2nd searched the decoy for aesthetic too; a "+" (8th) is safe and leaves points on the table.
- **12 of 16** minified SVG paths (relative coordinates, colour groups, scour or SVGO) to spend more of the 10 KB on shapes. *Why:* at a fixed byte cap, every byte saved is another polygon of detail, and detail is VQA. *Assessment:* pure engineering with no fragility; 19th called the converter the most impactful factor and 10th built its pipeline around it. Transfers to any size-capped output.
- **11 of 16** chose among candidates with a PaliGemma yes/no question as a VQA proxy; 4 used an embedding or reward model instead or as well (SigLIP for 3rd and 16th, LLaVE for 14th, ImageReward for 18th). *Why:* the real questions are hidden, but the judge model is not, so asking it a generic question about the description estimates its answers. *Assessment:* the single most valuable selection tool for honest pipelines (the toy in section 6 puts it at about 0.05 when VQA varies), and useless once text pins VQA, which is why 1st dropped it.
- **9 of 16** generated 8 or more candidates per prompt, and 9 put the aesthetic score into the selection rule. *Why:* best-of-n turns compute into score, and aesthetic is the one term you can compute exactly. *Assessment:* returns shrink (under 0.01 aesthetic per doubling in the toy), so n is a floor-raiser, and speed tricks (DeepCache, HyperSD, Nunchaku, turbo models) exist to buy it.
- **6 of 16** re-implemented the metric's preprocessing locally (everyone else is unknown, not no), and 6 added a searched aesthetic patch, frame or border. *Why:* the judge never sees your render, only its softened copy, so you must score the same copy; and a frozen aesthetic head rewards some pixels regardless of content. *Assessment:* the re-implementation is mandatory and transferable; the patches and frames are adversarial examples that would not survive a new aesthetic model.
- **5 of 16** fine-tuned the generator; 2 of those (4th DRaFT, 12th Flow-GRPO) trained it against judge-like rewards. *Why:* a better starting distribution helps every candidate, where selection helps only the winner. *Assessment:* the most durable investment on the list, paid before the clock starts; 4th (+0.03 LB reported) and 12th (local 0.72 to 0.77) give the only measured deltas for it.
- **2 of 16** shipped diffvg refinement (3rd and 4th), and **2 of 16** hid text from OCR (1st and 2nd). *Why:* diffvg makes the SVG itself differentiable, so shapes can be tuned against the judge; hidden text exploits the two-lane gap. *Assessment:* the four teams that did either took four of the top five places. diffvg is the honest, fragile-to-install path; hidden text is the cheap path that a one-line metric change would close.

The generator families split FLUX 6, SDXL family 5, SD3.5 Medium 3, Lumina 1.

**Table stakes.** Diffusion image, vectorise, compress hard, generate as many candidates as the minute allows, pick with a PaliGemma proxy, put a decoy in the corner. Almost everyone built on Rich Olson's public notebook: run the metric inside your own notebook and keep the best of several tries.

**What separated the top 5 from 6 to 20.** Each of the top five attacked the *judge* in one deliberate way beyond best-of-n: hidden text (1st, 2nd), shapes optimised through a differentiable copy of the preprocessing (3rd), judge-like rewards backpropagated into the generator (4th), a gradient-searched aesthetic patch (5th). The scores show it: a 0.026 cliff between 3rd and 4th, larger than the 0.019 between 6th and 15th.

**Contradictory findings.** One generic yes/no proxy question beat generated question sets for 4th, 5th, 9th and 16th, while 15th called splitting the description into three questions his main boost. diffvg was the core of 3rd and "worked amazingly well" for 4th, but failed for 2nd, 5th and 8th. Frames helped 6th, 9th and 10th and failed for 16th.

## 6. The winning solution, explained

![Anatomy of the 1st-place SVG on a 384-pixel canvas: a 3-letter decoy top left, the diffusion drawing at 40% size top centre, the description as text with a faint pixel pattern behind it, and searched aesthetic artifacts around it, with the five-step pipeline alongside](/imgs/blogs/kaggle-drawing-with-llms-solutions-7.webp)

Conor Mac Amhlaoibh, huanligong and kenyeungtech, team "new team name", led public (0.79038) and private (0.79058). Their writeup summarises the method in five steps, and the comment thread under it fills in the reasoning. Everything below is from those two places unless marked as mine.

**Intuition.** The judge wants answers to its questions and a pretty picture. Text supplies nearly all the answers, if OCR does not punish it. So give the judge a small drawing for looks, hidden text for answers, and spend the rest of the canvas on whatever the aesthetic model loves. Then, because the answers are already paid for, choose among candidates on looks alone.

### The pipeline, step by step

**Step 1: 64 cheap images.** Segmind's SSD-1B, a distilled SDXL, at 384 by 384 and guidance 8, with the Tiny AutoEncoder for SDXL in place of the full VAE, a 12-step DPM-Solver multistep scheduler, and DeepCache (`cache_interval=2`, `cache_branch_id=0`), which reuses high-level UNet features across adjacent steps. Both T4s generate in parallel, 32 images each. Multithreaded, the 64 images took about 15 seconds; because of the Kaggle Packages threading bug they shipped the single-threaded version, about 30 seconds. The prompt begs for clip art ("flat vector illustration, flat color blocks, hard color boundaries, solid fills, clipart style ... vector art of {description}") and the negative prompt bans photorealism, gradients, soft edges, text, signatures, watermarks and picture frames. Asked why SSD-1B, Conor answered that they wanted "small and fast" with a small VRAM footprint so batches could be large; with SDXL-Turbo they "didn't see much difference". Image quality was deliberately not the lever.

**Step 2: trace to polygons.** Downsample, quantise to six colours, extract OpenCV contours per colour, simplify to polygons, scale back up, write compressed paths. Rank paths by size, centrality and simplicity, and add them until 6,000 bytes. About 2.5 seconds for all 64. Note the budget: 6,000 of the 10,000 bytes go to the drawing; the rest is reserved for text and artifacts.

**Step 3: compose the canvas.** Shrink the drawing to 40%, top centre. Put three visible characters top left: a search over three-letter strings found "ZOK" gave the highest average aesthetic with no VQA loss. Below the drawing, write the description with stopwords removed, as heavily compressed paths, over a full-canvas pattern drawn first, underneath everything: a 10 by 10 tile holding four single-pixel squares (white, yellow, green, blue) at opacity .1. Then add artifacts found by genetic algorithm, hill climbing or "a manual guess and check approach": a 5 by 4 patch of coloured squares (four variants tested per image), green "KUZ", green "3Q3", grey "SSQ", and green "FRANCE XK ARTS" when space allows.

![The 1st-place hiding trick as the code does it: faint dots lie under grey letters on a transparent canvas; the RGB conversion turns the background black and the dots bright for OCR; the median filter then removes the dots and leaves dim letters for VQA](/imgs/blogs/kaggle-drawing-with-llms-solutions-22.webp)

**Why the pattern works.** The writeup calls it a pattern over the canvas, and an earlier version of this post drew it sitting on top of the letters. The [1st-place notebook](https://www.kaggle.com/code/conormacamhlaoibh/new-team-name-1st-place-solution) shows otherwise. The pattern rectangle is concatenated first, and the drawing, patches, decoy and prompt glyphs are painted over it:

```python
SVG_BASE = """
<svg viewBox="0 0 384 384">
    <defs>
        <pattern id="a" x="0" y="0" width="10" height="10" patternUnits="userSpaceOnUse">
            <g opacity=".1">
                <path fill="#fff" d="M1 1h1v1H1z"/>
                <path fill="#ff0" d="M4 2h1v1H4z"/>
                <path fill="#0f0" d="M6 8h1v1H6z"/>
                <path fill="#00f" d="M9 5h1v1H9z"/>
            </g>
        </pattern>
    </defs>
    <rect width="100%" height="100%" fill="url(#a)"/>
</svg>
""".replace("    ", "").replace("\n", "")
# ... later, per candidate:
svg = f'<svg viewBox="0 0 384 384">{svg_adv_body}<g transform="scale(0.4) translate(300, 30)">{svg_img_body}</g>{SVG_RECT}{SVG_TEXT}</svg>'
svg, last_line_free = add_compressed_text_to_svg(svg, prompt, max_n_lines=5)
```

The other half of the trick is one call in the metric's renderer, visible in the metric copy the [2nd-place team used](https://www.kaggle.com/code/guoooooooss/for-ocr-attack): the PNG is converted with `.convert('RGB')`, which discards alpha. The canvas has no background, so it becomes black, and a white dot at 10% opacity becomes a fully white pixel (the same for yellow, green and blue). OCR therefore does not see a faint haze; it sees dim `#444` strokes, 13 characters to a line, on black among saturated dots, and by the team's report returns only "ZOK". VQA and the aesthetic model read the copy that went through the size-9 median filter, which deletes isolated pixels, so the dots vanish and the letters remain. I confirmed the pixel behaviour by rendering a re-creation through the same filter chain; I did not run PaliGemma, so the OCR and VQA readings are the team's. Conor added after the competition in [another thread](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581016) that dark text (`#555` and darker) on noise-like patterns was not picked up while lighter text was. He also said the hiding fails if OCR runs on the fully processed copy, and that another noise pattern and text format they found afterwards survived that change.

**Step 4: re-render through the judge's eyes** with their own faster re-implementation of the preprocessing, which "produces almost identical results". Speed matters because this runs 256 times per description (64 images, each with four variants of the colour patch).

**Step 5: keep the prettiest.** Return the SVG with the highest aesthetic score, aesthetic alone. On validation, the selected SVGs averaged aesthetic about 0.563 and VQA about 0.88. A text-only fallback (decoy, description, the suffix "AMAZING EUROPE OIL ART EUROPE", a few artifacts) covered timeouts and exceptions; its aesthetic was always lower, and they are confident their best submissions never used it.

**Compute budget.** Two T4s, about a minute per description (9 hours for 500). The saved run of the [notebook](https://www.kaggle.com/code/conormacamhlaoibh/new-team-name-1st-place-solution) logs 53.0 seconds for one prompt: 27.8 s to generate 64 images, 2.3 s to vectorise, 19.2 s to render and filter 256 candidates, 3.5 s to score them. So the judge-side preprocessing, not the aesthetic model, was the second-largest cost, which is why they rewrote it. Not loading PaliGemma for selection is part of why this fit at all. The notebook's prompts also differ from the writeup's: the positive prompt asks for "flat vector illustration ... saturated flat colors, minimalist ... no shading, no blending, no background elements", and the negative list adds "details", "thin lines", "dots" and "hatching".

**How they iterated.** Locally, they generated 128 images per training prompt once and converted them to SVGs. To test a new aesthetic idea they appended paths to those stored SVGs and rescored, with no diffusion in the loop. That is why a search over three-letter strings, a genetic algorithm over coloured squares and a hill climb over phrases like "FRANCE XK ARTS" were affordable.

The selection code is short, and it shows the whole design in order:

```python
images_diff = self.generate_images(prompt, num_inference_steps=12, guidance_scale=8.0, num_images_per_prompt=64, batch_size=32)
svgs = [
    image_to_svg(image_diff, f_downsample=2, max_size=6000, n_colors=6, min_area=1.0, eps_ratio=0.01)
    for image_diff in images_diff
]
_svgs = []
for svg in svgs:
    _svgs.extend(combine_svg_with_adversarial(svg, prompt))   # 4 patch variants each
svgs = [svg for svg in _svgs if len(svg) <= 10000]
images_proc = [process_image(svg_to_image(svg)) for svg in svgs]
```

Line by line: one batched diffusion call; a fixed-budget trace at 6,000 bytes; each drawing is wrapped in the pattern, text and artifacts four times with a different corner patch; anything over the cap is dropped; each survivor goes through one random crop and the filter chain before the aesthetic model ranks it. Because each candidate gets its own crop, part of the ranking is crop luck, which fits their report that averaging several preprocessing draws was something they tried.

### Why aesthetic alone, and a toy that shows it

A commenter asked the obvious question: VQA weighs more in the metric, so how can you ignore it when choosing? A teammate gave three reasons: a VQA proxy costs time and GPU; aesthetic can be simulated exactly but VQA cannot without the hidden questions; and after the text attack most candidates already sit above 0.9 VQA, so "it doesn't make much difference which one we select". Their experiments agreed: adding a simulated VQA score did not select more accurately.

The toy below makes that argument concrete. The score formula is the competition's; the candidate distributions are mine and only illustrative. Each candidate gets an aesthetic around 0.50 and a VQA around 0.88. "Pinned" means hidden text keeps VQA within a narrow band (standard deviation 0.02); "not pinned" means an honest drawing whose VQA swings (0.10). The proxy sees VQA with noise of 0.05, as any proxy without the real questions would.

```python
# Illustrative toy: why 1st place could select on aesthetic alone.
# The score formula is the competition's; the candidate distributions are made up.
import random, statistics

def score(v, a, beta=0.5):            # harmonic_mean(vqa, aesthetic, beta=0.5)
    return (1 + beta**2) * v * a / (beta**2 * v + a)

random.seed(0)
def candidates(n, v_sd):
    # hidden text pins VQA near 0.88; aesthetic varies with the drawing + artifacts
    return [(min(1, random.gauss(0.88, v_sd)), random.gauss(0.50, 0.03)) for _ in range(n)]

print("score at the 1st-place averages (V=0.88, A=0.563):", round(score(0.88, 0.563), 3))
print()
def proxy_pick(c, noise=0.05):      # a VQA proxy without the real questions is noisy
    return max(c, key=lambda x: score(x[0] + random.gauss(0, noise), x[1]))

print(" n   | best A | pick by A | A + noisy VQA proxy | oracle")
for n in (8, 16, 32, 64, 128):
    by_a, by_p, oracle, best_a = [], [], [], []
    for _ in range(2000):
        c = candidates(n, v_sd=0.02)
        pick = max(c, key=lambda x: x[1])
        best_a.append(pick[1])
        by_a.append(score(*pick))
        by_p.append(score(*proxy_pick(c)))
        oracle.append(max(score(*x) for x in c))
    m = statistics.mean
    print(f"{n:4d} | {m(best_a):6.3f} | {m(by_a):9.4f} | {m(by_p):19.4f} | {m(oracle):.4f}")
print()
print("same n=64, but VQA NOT pinned (sd 0.10 instead of 0.02):")
by_a, by_p, oracle = [], [], []
for _ in range(2000):
    c = candidates(64, v_sd=0.10)
    by_a.append(score(*max(c, key=lambda x: x[1])))
    by_p.append(score(*proxy_pick(c)))
    oracle.append(max(score(*x) for x in c))
m = statistics.mean
print(f"  pick by A {m(by_a):.4f} | A + noisy proxy {m(by_p):.4f} | oracle {m(oracle):.4f}")
```

```console
$ python3 -I winner_toy.py
score at the 1st-place averages (V=0.88, A=0.563): 0.791

 n   | best A | pick by A | A + noisy VQA proxy | oracle
   8 |  0.542 |    0.7824 |              0.7771 | 0.7893
  16 |  0.553 |    0.7867 |              0.7806 | 0.7956
  32 |  0.562 |    0.7905 |              0.7838 | 0.8010
  64 |  0.570 |    0.7936 |              0.7867 | 0.8061
 128 |  0.577 |    0.7959 |              0.7886 | 0.8103

same n=64, but VQA NOT pinned (sd 0.10 instead of 0.02):
  pick by A 0.7882 | A + noisy proxy 0.8413 | oracle 0.8563
```

![Toy simulation: left, the mean best aesthetic grows by under 0.01 per doubling of candidates from 8 to 128; right, at 64 candidates picking by aesthetic beats a noisy VQA proxy when hidden text pins VQA, and loses badly to it when VQA is not pinned](/imgs/blogs/kaggle-drawing-with-llms-solutions-20.webp)

Three things fall out. First, the formula on the team's own averages returns 0.791, their private score to three places. Second, with VQA pinned, a noisy proxy is *worse* than ignoring VQA (0.7867 against 0.7936 at n = 64): the proxy noise is larger than the real VQA spread, so it mostly picks uglier images. Without the pin the ranking flips and the proxy is worth about 0.05, which is why every honest team in the top 10 paid for one. The text hack and the selection rule are one design, not two. Third, best-of-n returns shrink: each doubling buys under 0.01 aesthetic. That matches their note that more than 64 images did not help on public, "although on the private LB this seemed to work quite well": a gain that small is inside public-board noise.

### Ablations, failures and the gap to 2nd

**What the writeup reports, and what it does not.** There is no per-component LB table: no number for the hidden text alone, the decoy alone or each artifact. The quantitative facts are the validation averages (aesthetic ~0.563, VQA ~0.88), the timings, and the search results ("ZOK" best among three-letter decoys). One more trace exists: huanligong later shared a [genetic-algorithm notebook](https://www.kaggle.com/code/huanligong/fork-of-ga-share2) that evolves 20 coloured squares as a border frame (population 24, 10 generations, fitness = mean aesthetic after preprocessing). Its saved run moves the aesthetic from 0.4234 to 0.4257, with the first improvement only at generation 4. It is a variant, not the submitted corner patch, but it matches "border placement did not work" and shows how little a blind colour search buys per run. I will not invent deltas.

**What did not work, per the team:** adding CLIP or VQA scores to the selection rule; more than 64 images (flat on public, apparently better on private); averaging aesthetic over several random applications of the preprocessing, to beat the random crop; and moving the colour patch to the border or to the left of the drawing.

**Why it beat 2nd.** 2nd place hid text too, with a different mask, and also tuned for aesthetic afterwards. The difference is what filled the rest of the canvas. 2nd shipped almost no drawing; 1st kept a real 6,000-byte diffusion drawing, stacked searched artifacts, and ranked 256 candidates by the exact aesthetic. 2nd's [notebook](https://www.kaggle.com/code/takuji/2nd-place-solution-ocr-attack) prints its own evaluation on 15 training prompts: score 0.810, VQA 0.948, aesthetic 0.517, OCR 1.000. 1st reported VQA about 0.88 and aesthetic about 0.563 on its validation set. The prompt sets differ, so this is not a head-to-head, but it points one way: 2nd was not short of VQA, it was short of looks. That replaces an earlier estimate here that assumed equal VQA.

**History.** Under the launch metric the same team had found, by gradient descent, 237 small squares plus a little text that scored 1.014 with aesthetic above 1.2. They arrived at the final metric already fluent in attacking the aesthetic head.

**Assessment.** The winning gain is carried almost entirely by the lane gap: hidden text buys VQA near 0.88 for a few hundred bytes, which no honest drawing reached (3rd's best honest pipeline reported 0.81). Everything else, the drawing, the artifacts, best-of-64, is a well-engineered search over the one remaining variable, and the toy says it is worth a few hundredths. Cost was low: a small diffusion model, no VQA at inference, a stored-SVG test bench. Fragility is extreme: one change to the OCR lane (running it on the processed copy) and this exact pattern dies, as Conor said himself, and a metric patch before the deadline would have reset the board. What transfers is not the pattern but the habit: read the scorer's code, list every place two checks see different inputs, and when one term of the objective is saturated, stop spending compute to estimate it. Against 3rd's alternative (optimise honest shapes through a differentiable judge), 1st is cheaper and 0.021 better here, and worth nothing the day the evaluator is fixed; 3rd's method survives that day.

## 7. The rest of the top 10, solution by solution

### 2nd: move on, 0.77776

![2nd place's lane gap on one word: in the lightly processed copy OCR reads, a dashed mask breaks the letters so only the uncovered "Zoe" registers; in the softened copy VQA reads, the dashes blur away and the description is legible (rendering illustrative)](/imgs/blogs/kaggle-drawing-with-llms-solutions-9.webp)

takuji, arsenypoyda, samson8, brianwilliamzhao and guoooooooss started with Stable Diffusion to SVG like everyone and stalled for a week. Then they reasoned from the metric: VQA weighs more than aesthetic, only text buys very high VQA, and "the penalty for OCR word count is applied before enhancement, while the VQA score is calculated after enhancement". So make text invisible before and visible after. A **dashed-line mask** over the text did it: OCR recognised only the uncovered letters. takuji hand-designed compact letters and masks that packed about 4,000 letters, with each word kept inside one column. That reached 0.652; everything after went into aesthetic. An A100 brute-forced the letters placed outside the mask over 15 prompts and found "Zoe", then came hearts, position tweaks, doubled short prompts and random inserted words. DiffVG failed on the non-differentiable augmentations. **What it bought:** 0.77776, 0.013 behind 1st, and a last-minute text-format rewrite kept them 0.008 ahead of 3rd. It is the purest metric attack in the top 20: almost no drawing.

**Assessment.** The insight is the same as 1st's (two lanes, two views) and arguably found more cleanly, since they derived it from the order of operations in the metric code. The weakness is the canvas: once roughly 4,000 hand-designed letters fill it, the only aesthetic levers left are inserted words and small shapes, and 1st's search over a real drawing plus artifacts had more room. Cost was mostly human (hand-built glyphs and masks) plus one A100 search. It transfers only as a warning to evaluators, and it is the entry a metric patch would have hurt most.

**What the notebook adds.** The mask is an SVG pattern of short yellow bars laid over black letter paths inside the same group, so it covers exactly the text block:

```python
self.pattern_2_08 = """<pattern id="p" width="15" height="20" patternUnits="userSpaceOnUse"><rect x="0" y="1" width="10" height="3" fill="yellow"/><rect x="5" y="6" width="10" height="3" fill="yellow"/><rect x="2" y="11" width="10" height="3" fill="yellow"/><rect x="0" y="16" width="4" height="3" fill="yellow"/><rect x="9" y="16" width="6" height="3" fill="yellow"/></pattern><rect width="{width}" height="{height}" fill="url(#p)"/><rect x="0" y="380" width="130" height="{last_height}" fill="url(#p)"/>"""
# ...
ga = GA(func=object_func, n_dim=num_channels, size_pop=pop_size,
        max_iter=max_generations, prob_mut=mutation_rate,
        lb=[width/translate_rate, height/translate_rate, 22, height],
        ub=[self.tranlate_dict_w[str(translate_rate)], self.tranlate_dict_h[str(translate_rate)], 142, 330],
        precision=1)
best_position, best_fitness = ga.run()
```

![2nd place's genetic search: the only four numbers searched are the dash mask's width and height and the position of a ZOE badge with two hearts; fitness is the aesthetic score alone, and OCR is checked afterwards on up to three finalists](/imgs/blogs/kaggle-drawing-with-llms-solutions-24.webp)

The genetic algorithm (scikit-opt, population 50, 50 generations, mutation 0.02) searches only four integers: the mask's width and height and the position of a black badge that carries "ZOE" in gold strokes between two red hearts. Its fitness is the aesthetic score alone, under one fixed crop seed (42), so it is tuned to one crop. OCR is not in the fitness; it is checked afterwards on up to three finalists, stopping at the first that scores 1.0. Before that, a wording search samples stop-word subsets (up to 15), doubles prompts of four words or fewer, and only if the best aesthetic is under 0.49 tries suffixes such as "best quality". The library was locally modified (a teammate said the change only added a timer), so I do not rely on what its population arrays hold. One forum comment also sharpens the diffvg failure: their SVG used `pattern` and `translate`, which diffvg does not support, while colour-only optimisation under the older metric had passed 1.1 aesthetic.

### 3rd: CP GMs, 0.76947

![3rd place's loop: FLUX.1-schnell candidates traced by vtracer and filtered by SigLIP, then 200 Adam steps that push gradients from the aesthetic, SigLIP and MSE losses back through a differentiable copy of the judge's crop, JPEG, median, low-pass and bilateral steps into the SVG's control points and colours](/imgs/blogs/kaggle-drawing-with-llms-solutions-10.webp)

c-number and daiwakun did the opposite, and their title says it: "VQA/AES = 0.81/0.64", no text hack. FLUX.1-schnell drew 8 candidates from four prompt templates; vtracer traced them, with a binary search on input resolution to fit the cap; SigLIP so400m (the image tower inside PaliGemma 2) kept two, and a short trial optimisation picked one. Then the core: **pydiffvg** tuned path control points, fill and stroke colours and widths for 200 Adam steps against negative aesthetic, negative SigLIP similarity to the target bitmap, and MSE to it, all computed after `ImageProcessorTorch`, a differentiable (or straight-through) copy of every preprocessing step, including JPEG. **Why it worked here:** the judge never sees your SVG, only a softened, cropped, compressed render, so shapes tuned on the clean render are tuned for the wrong image. **What it bought:** the best honest score, 0.021 behind 1st, with the highest aesthetic on the iso-score chart; what it lacked was the VQA only text could buy.

**What the submitted code actually runs.** The [submitted notebook](https://www.kaggle.com/code/cnumber/fork-of-flux-baseline-75c113) and the [cleaned-up one](https://www.kaggle.com/code/cnumber/cp-gms-3rd-place-solution) differ from the writeup on JPEG:

```python
class OptimizationArgs:
    iterations = 200
    jpeg_iter = 200
    w_aesthetic = 100.0
    w_siglip = 100.0
    w_mse = 5000.0
    lr_points = 0.3
    lr_color = 0.01
# inside the loop:
    if t < args.jpeg_iter:
        processed_img_render_batch = image_processor_torch.apply(img_render_batch, skip_jpeg_compression=True)
    else:
        processed_img_render_batch = image_processor_torch.apply(img_render_batch)
```

`t` runs from 0 to 199 and `jpeg_iter` is 200, so the branch that applies JPEG never executes (the figure above and the writeup list JPEG as part of the chain). Gradients flow through the crop, a median filter built from `unfold`, a hard circular FFT low-pass and kornia's bilateral blur. Warmup is 0 and the stroke-width learning rate is 0, so in practice the search moves points and colours. The loop also returns the last iteration, not the best: the code that would keep a copy of the best is commented out. The saved run shows what that costs.

![3rd place's saved run: aesthetic score 0.497 at iteration 1, 0.635 at 50, 0.710 at 150 and 0.657 at 200, which is the version returned; the JPEG step is skipped at all 200 iterations](/imgs/blogs/kaggle-drawing-with-llms-solutions-23.webp)

| Iteration | 1 | 50 | 150 | 200 (returned) |
| --- | --- | --- | --- | --- |
| Aesthetic, one saved run | 0.497 | 0.635 | 0.710 | 0.657 |

This is one prompt and four logged points, so it is an illustration of variance, not an ablation. Still, the first 50 steps buy most of the gain, and keeping the best iterate would have cost a few lines. That run took 58.9 s in total, 34.7 s of it in the 200 steps. c-number wrote in the comments that without the main optimisation the aesthetic stayed below 0.5, and that the torch copy and the real processor disagreed on aesthetic by at most about 0.15, a large error bar that partly comes with skipping JPEG (my inference).

**Assessment.** This is the technique I would carry into real work. A differentiable copy of the evaluator's preprocessing turns a black-box judge into a loss, and it would survive the patch that kills 1st and 2nd. Its cost is engineering (straight-through gradients for non-differentiable steps, pydiffvg's fragile install) and runtime (200 Adam steps per prompt on a T4). The 0.81 VQA is the ceiling of an honest drawing under this judge, and the 0.021 gap to 1st is the price of honesty here, not a flaw in the method.

### 4th: Kevin Clark, 0.74314

![Training the generator on the judge: 4th place's DRaFT-LV LoRA on SD3.5 Medium reported about +10% aesthetic, +5% VQA and +0.03 on the leaderboard; 12th place's Flow-GRPO run took local score from about 0.72 to 0.77 and local VQA from 0.82 to 0.91](/imgs/blogs/kaggle-drawing-with-llms-solutions-11.webp)

**What.** A LoRA on Stable Diffusion 3.5 Medium (T5 encoder dropped to save memory) trained by **DRaFT-LV**, which backpropagates a reward through the last sampling steps instead of using the noisy estimates RL or DPO rely on. **Why it fit.** Every part of this judge is a differentiable network, so its gradient is free information; and because vectorisation is lossy, one reward was minus the LPIPS distance between an image and its own SVG conversion. **How.** GPT-4o wrote 1,000 prompts with questions, in two stages (50 categories, then prompts). Rewards: HPSv2, PickScore, the competition aesthetic and the one-question proxy "Does the image show {prompt}?", faster and apparently better than real question sets. At inference: a heuristic converter after Rich Olson's, **diffvg** minimising L1 to the diffusion image ("worked amazingly well"), Rich Olson's decoy, about 60 seconds of generation per prompt (typically 5 or 6 candidates), and the highest proxy among those with OCR score 1. **What it bought:** about +10% aesthetic, +5% VQA, +0.03 on the board, and no more prompt engineering. His [repo](https://github.com/clarkkev/svg-diffusion) notes it was the only top-5 entry that did not attack the metric, which makes it the one to study if your metric will not move.

**Assessment.** Most of the gain sits in moving the generator rather than the selection: a better starting distribution helps every candidate, so best-of-6 from a tuned model competes with best-of-28 from a stock one (5th). The LPIPS-to-own-SVG reward is the clever part, because it targets the lossy step everyone else only patched afterwards. Costs: 1,000 GPT-4o prompts and a reward-fine-tuning run before the competition clock, then a slow 60-second inference. The 0.026 drop from 3rd to 4th measures what refusing the metric exploits cost, and it is the most transferable result in the top 5 for anyone whose evaluator is a learned model.

**What the code adds.** Clark released [training code](https://github.com/clarkkev/svg-diffusion/blob/6b0db3d40fdb50b24e0740b0c2d14097d9dd5843/draft.py), a [Colab](https://colab.research.google.com/drive/16N2tihVUed5zPqRYWIpuoVZz_wJbaOLj), the [submission notebook](https://www.kaggle.com/code/kevlark/4th-place-solution-sd3-5m-draft-diffvg) and the [LoRA weights](https://www.kaggle.com/models/kevlark/sd3.5med-lora-10b). The repository has no licence file, so here is the reward step as my own pseudocode rather than a copy:

```console
for each optimiser step (every 2 batches of 2 prompts):
    repeat 3 times:
        pick a noise level t in [30, 300]; noise the current sample to t
        x0 = one denoising step with gradients; decode x0 to an image
        g  = gradient of the summed weighted rewards with respect to the image
        backpropagate g through x0 into the LoRA
    clip gradient norm to 10; Adam step (lr 1.5e-4)
```

The repository lists six rewards with these weights; the writeup names five and omits SigLIP2:

| Reward | Weight |
| --- | --- |
| PaliGemma yes-probability ("Does this image show ...?") | 100 |
| PickScore | 40 |
| HPSv2 | 25 |
| LPIPS to the image's own SVG | 20 |
| SigLIP2 (not in the writeup) | 2 |
| Competition aesthetic | 0.2 |

The weights are not comparable as shares, because the raw scales of the rewards differ. The LPIPS term is only computed on every other step, when the SVG is rebuilt. Other settings: LoRA rank 32, 384 pixels, 25 sampling steps at guidance 7, T5 dropped; the fine-tune took 18 hours on one A100 (author's comment). The submission loads the step-4000 checkpoint and **scales the LoRA by 0.7**, neither of which the writeup says. It also has a second pass: after ranking by VQA, up to five top candidates get another 40 diffvg iterations before the decoy and OCR check, and if even the best OCR factor is under 0.1 it returns a plain grey rectangle. A sizing copy of each SVG with worst-case `999 999` coordinates lets diffvg move points without breaking the byte cap, a neat trick.

The published numbers are the closest thing to an ablation from the top 4:

| Effect of the DRaFT-LV LoRA | Reported change |
| --- | --- |
| Aesthetic | about +10% |
| VQA | about +5% |
| VQA on training prompts, abstract | 0.784 to 0.808 |
| VQA on training prompts, other categories | 0.836 to 0.877 |
| Leaderboard | about +0.03 |

Sources are the writeup and its comments. No per-reward ablation was published, so which of the six rewards carries the gain is unknown.

### 5th: tomirol, 0.73168

![5th place: three overlapping lanes (SDXL-turbo on one GPU, VTracer on the CPU, a PaliGemma 10B-448 proxy on the other GPU) yield 28 SVGs per prompt in about 55 seconds, and a gradient-found patch of about 3.5 KB lifts average aesthetic to about 0.7 (block widths illustrative)](/imgs/blogs/kaggle-drawing-with-llms-solutions-12.webp)

**What.** More candidates per minute than anyone, plus a universal patch for the aesthetic model. **Why it fit.** Best-of-n improves with n, so throughput is score; and a frozen aesthetic head reads every image the same way, so one patch lifts any drawing. **How.** Beam search over about 200 candidate prompts kept 20 or more; VTracer traced each in under 2 seconds to about 6 KB. The proxy followed the [VQAScore paper](https://arxiv.org/abs/2404.01291), P("Yes") against P("No") for "Does this image contain {description}?", and beat Qwen-2.5 question sets; PaliGemma 10B-448 beat every smaller variant. Diffusion on one GPU, VTracer on the CPU and the proxy on the other GPU ran as three processes: 28 SVGs per prompt in about 55 seconds. For the patch, gradient ascent through a differentiable copy of preprocessing, aesthetic and VQA tuned a roughly 100 by 100 pixel path patch over 150 background images, kept away from the edges because of random crops. **What it bought:** average aesthetic of about 0.7 from the patch alone, for about 3.5 KB; patches above 0.8 cost too much VQA. Public 4th, private 5th.

**Assessment.** Two independent gains. Throughput is honest and general: three overlapping processes is plain systems engineering, and the proxy follows a published method (VQAScore) rather than a guess. The patch is an adversarial example for the aesthetic head; it is cheap at inference (3.5 KB, no compute) but it is exactly the kind of exploit a rescore or a new aesthetic model removes, and the writeup's own cap (above 0.8 costs VQA) shows it was already near its limit. Compared with 1st, the patch buys aesthetic but no VQA, and VQA is the heavier term.

**What the code adds.** The submitted server lives in a [Kaggle dataset](https://www.kaggle.com/datasets/tomirol/sdxlserver) rather than the GitHub repository. It runs three FastAPI processes: VTracer on the CPU (the image is downsized to 192 pixels before tracing), SDXL-Turbo with 28 prompt variants at 4 steps on one GPU, and PaliGemma 2 10B-448 quantised to 4-bit on the other. Selection is the yes-probability alone, each candidate scored with the patch already merged; the white "O" decoy is appended after selection. One claim does not survive the code. The writeup says adding "no text" and "no other colors" to the negative prompts helped a little, but the submitted call is:

```python
images = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=4,
    guidance_scale=0,
```

Diffusers applies classifier-free guidance only when `guidance_scale` is above 1, so the negative prompt cannot have acted in the submission. Any benefit came from the same words in the positive suffixes, or from earlier experiments with guidance on.

The patch search is visible in the repository ([source](https://github.com/matheuspf/draw/blob/fe22610f1cac5752c7dc3a51014fddbf80d3dc99/src/optimization/diffvg_aest_v2.py), MIT): black pixels of the patch canvas are replaced by a random real background, then cropped, preprocessed and scored.

```python
mask = (img < 1e-6).all(dim=0).unsqueeze(0).float()
img = img + mask * bg
# ... random 5% crop
img = apply_preprocessing_torch(img)
loss = aesthetic_score_gradient(aesthetic_evaluator, img).mean()
```

That file optimises aesthetic only. The [patch files](https://www.kaggle.com/datasets/tomirol/aestsvg) carry a score in each file name, but the names are not a controlled study: the scoring protocol is not documented, and the sizes in several names do not match the files. The file named for a 32 px patch starts with a 48 px square, the "128 px + 32 px" one with a 96 px square like the shipped file's, and the "four 96 px" one holds a single 96 px patch.

![5th place's aesthetic patch files, scores read from file names: from 0.546 through 0.709 for the shipped one to 0.782 for a file named for four 96 px patches; names do not reliably describe contents](/imgs/blogs/kaggle-drawing-with-llms-solutions-25.webp)

| Patch file (label taken from its name) | "32 bottom" | "48" | "96", best | shipped | "144" | "128_32" | "96_x4" |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Score in name | 0.546 | 0.593 | 0.712 | 0.709 | 0.702 | 0.733 | 0.782 |

The most this supports is that the author kept several variants scoring around 0.7 and shipped one of about 0.71, while at least one file scored higher. The writeup adds the constraint the names cannot show: above 0.8 was possible with many more bytes, at a cost to VQA, so it settled on about 3.5 KB.

### 6th: Grand Painting Artists, 0.72474

![6th place's canvas in three frames: stray text found by EasyOCR, then painted over and colours grouped, then one background rectangle with a rounded frame and a Z decoy](/imgs/blogs/kaggle-drawing-with-llms-solutions-26.webp)

**What.** FLUX.1-schnell at 384 pixels, chosen for prompt adherence, 9 candidates per description from two templates. **Why it fit.** A generator that draws its own text hands OCR a penalty, so they removed it: **EasyOCR** found text regions and filled them with the average colour. **How.** Encoding text once per prompt cut 9 images from 49.5 to 24.9 seconds. After vtracer, K-means grouped colours into 16 clusters and replaced the largest by one background rectangle, saving bytes for the subject; a "Z" decoy sat bottom right and a rounded frame took a searched colour. Selection added aesthetic, OCR fixed at 1.0 and a one-question proxy. **What it bought:** public 5th, private 6th. These details are from the [Rist Inc. deck](https://speakerdeck.com/rist/drawing-with-llms), in Japanese; the translation is mine.

**What else the deck says.** The two templates were "Stylized vector art of {description}, up to 4 colors, max 5 objects, bold, flat, clean lines" (5 images) and "Modern flat illustration with cartoon-style outlines of {description}, simple shapes, solid colors" (4). The vectoriser accepted a file only between 8.5 and 10 KB, retuned VTracer otherwise, and after five failures fell back to adding polygons one at a time. The pseudo-score used one question, "Does the image match the description: ...? yes or no", counting capitalised Yes and No tokens too, which they say tracked real question sets better. Local validation used about 100 description and question sets written by DeepSeek V3, keeping a new one only if its SigLIP similarity to all others was at most 0.7, and they report strong leaderboard correlation until late. In their retrospective the biggest single jump was swapping SDXL-Flash for FLUX.1-schnell; zero-shot Qwen SVG sat around 0.5 to 0.6.

**Assessment.** The EasyOCR clean-up is the most reusable idea here: it fixes a defect of the generator (stray text) with a cheap detector instead of fighting it in the prompt, and the K-means background rectangle is a smart byte saving. The text-encoding cache is a small, free speed-up anyone can copy. The deck gives no ablation table, so how much each piece carried is unknown; the one ranked claim is that the generator swap mattered most. The frame and decoy colour search is a light form of aesthetic targeting, the same family as 1st's and 5th's but far smaller.

### 7th: JJ, 0.72123

**No writeup.** JJ (jerry4083, solo) posted nothing on the writeups tab, in forum titles or in comments, and searches of the web, GitHub and Hugging Face found no external write-up, repository or model either. The only facts are the leaderboard's: 0.72123 private, up from 15th on public, one of the larger climbs inside the top 10. I will not guess a method from the score.

### 8th: Psiilu, 0.71961

![8th place's self-distillation: across 16 earlier runs of prompted FLUX-schnell and SDXL, the best image per prompt by local score becomes training data for SDXL, which then draws 14 to 18 candidates picked by a one-question proxy (tiles illustrative)](/imgs/blogs/kaggle-drawing-with-llms-solutions-14.webp)

**What.** philippsinger and ilu000 fine-tuned SDXL on the best images from 16 of their own earlier runs of prompted FLUX-schnell and SDXL models, ranked by local validation score. At inference the tuned SDXL draws 14 to 18 candidates per description, VTracer traces them, and a one-question proxy picks one.

**Why it fit.** Best-of-n with a judge proxy is an expensive teacher: each of those 16 runs spent its whole budget finding one good image per prompt. Distilling those winners into the weights moves the whole generator, so every later candidate starts from a better distribution and a smaller n is enough. It is the cheap cousin of 4th's reward fine-tuning: no gradient through a reward, just supervised training on what the reward already chose.

**How.** Validation was a few hundred generated description and question samples. Local scores ran a little above the board but correlated well, with high variance on both, so their two final picks were high-scoring submissions that differed only by seed, a hedge against the noise. Both GPUs generated and scored in parallel, each single-threaded; Kaggle Packages context errors forced an API-based setup (they note newer kagglehub fixes it). SVG conversion used tuned VTracer settings, `scour` minification and image downsizing until the file fit 10 KB. OCR protection was a small "+" in a corner, "very robust and cheap" but, by their own judgement after reading other writeups, worse for aesthetic than other decoys. The proxy was one question, "Does this look like {prompt}?", scored yes against no, with the judge's preprocessing cut to a median blur to save time.

**What did not ship.** diffvg with differentiable preprocessing gave promising local results and died on a "Package Prediction Error". Differentiable attacks on the aesthetic score had "very limited success with all the defense mechanics in place and while keeping VQA score high". In hindsight they named diffvg and prompt-image similarity scores (what 3rd and 16th used) as the missing pieces.

**What it bought:** 0.71961, public 11th to private 8th. The writeup gives no ablation for the fine-tune itself.

**Assessment.** Self-distillation is the most transferable idea in ranks 6 to 10: any team that already runs an expensive best-of-n can turn its logs into training data for free. Its limit is that it learns the proxy's taste, including its mistakes, and the gap to 4th (0.024) suggests a reward with gradients (DRaFT) moves the generator further than imitation of past winners. The seed-hedged final pair is a sound answer to a noisy board. The "+" decoy is the clearest small loss: cheap and safe, but 1st's searched "ZOK" shows the decoy itself was an aesthetic lever.

### 9th: linrock, 0.71473

![9th place's LoRA data: images from FLUX dev and Hyper SDXL, quantised to 24 colours and filtered, keeping the top image per prompt by PaliGemma 2 VQA and aesthetic; below, frame variants on a green background found by differential evolution (renderings illustrative)](/imgs/blogs/kaggle-drawing-with-llms-solutions-15.webp)

**What.** An SDXL LoRA trained on images that already look traced. **Why it fit.** Trained on flat images, the generator draws what the tracer can keep, so less is lost at the 10 KB step. **How.** 1.5k LLM-written descriptions; images from FLUX dev and Hyper SDXL quantised to 24 colours and filtered, keeping the top image per prompt by PaliGemma 2 VQA and aesthetic; diffusers' LoRA script with offset noise 0.0357 so high-contrast images were learnable; SDXL at 8 steps, 768 pixels. Selection combined basic yes/no questions; differential evolution searched image modifications, and frames on green backgrounds did well. **What it bought:** a generator that beat every base model, community LoRA and prompt he tried; public 13th to private 9th. His verdict: no useful role for LLMs beyond data generation.

**What the files add.** linrock's [LoRA model page](https://www.kaggle.com/models/linrock/sdxl-lora) holds eight variants, which record the search path (no scores attached): from 98 images up to 1,008, offset noise 0.0357, 0.05 and 10-20 epoch runs, rank 64 and 128. The one used is named for 1,670 images, harmonic-mean filtering, rank 64, learning rate 1e-4, SNR gamma 5 and 20 epochs. The notebook draws with 5 fixed seeds at 768 pixels, 8 steps, guidance 5, and picks by VQA only (the harmonic mean is computed and printed, then unused). The proxy is three yes/no paraphrases of "Does the image show ...?". The winner then goes into a fixed green-gradient and brown-frame template, with a short search over gradient directions, frame browns and shadow opacities, and is mirrored horizontally only if the aesthetic gains more than 0.005.

**Assessment.** Training on pre-quantised images is the right fix for a lossy last step: rather than tracing better, make images that lose little when traced. It is cheaper than 4th's DRaFT and reached a similar idea from the data side; the 0.028 gap to 4th is roughly the value of rewarding convertibility directly instead of approximating it with 24-colour quantisation. The differential-evolution frame search is an aesthetic exploit of the 5th-place kind, smaller and safer. Transfer: high for the LoRA recipe, low for the frames.

### 10th: BERA, 0.71389

![10th place: HyperSD cuts Flux.1-dev from 50 to 8 steps so a 4-bit pipeline fits one T4, and selection walks down the VQA-plus-aesthetic ranking past candidates that fail OCR to the first that passes (candidate scores illustrative)](/imgs/blogs/kaggle-drawing-with-llms-solutions-16.webp)

**What.** benbla and raki21 bet on image quality first: fit the larger Flux.1-dev onto one T4, then make the conversion to SVG as faithful as 10 KB allows, then select with the competition's own evaluators.

**Why it fit.** A bigger generator follows prompts better, which is VQA, the heavier term. The bottleneck after that is conversion, so they treated the byte cap as an optimisation problem rather than a fixed setting. A hard OCR gate at selection time is cheap insurance against the one failure that zeros a row.

**How, generation.** A HyperSD LoRA cut Flux.1-dev from 50 sampling steps to 8, Nunchaku loaded the transformer in a much faster form, and every component was quantised to 4-bit with bitsandbytes so the pipeline fit a single T4: about 10 images in about 20 seconds. Parallel generation only worked after moving to the newest Nunchaku dev build, and Nunchaku itself had to be forked, installed from GitHub and its binary loaded by hand.

![10th place's SVG shrink step: on the left, a point within 2 pixels of the line through its neighbours is dropped while a point 6 pixels off is kept; on the right, a binary search over a vtracer parameter keeps the most detailed version that fits under the 10,000-byte cap (byte values illustrative)](/imgs/blogs/kaggle-drawing-with-llms-solutions-21.webp)

**How, conversion.** vtracer produced layered SVGs; a geometric pass dropped any point B lying within 2 pixels of the line from A to C, removing points that add no visible curvature; SVGO compressed the result (wrapped in Python and installed from a private GitHub repo with a personal access token, since the package system would not take it). Around this they ran a binary search over vtracer parameters for the most detailed configuration under 10,000 bytes, on 4 processes because it was the slow step. Two small "M" watermarks, one black and one white, served as OCR decoys.

**How, selection.** Score all candidates with the VQA and aesthetic evaluators, rank them, and walk down the ranking to the first that passes OCR, which they call "a major pain point". On that winner, try a variant with a gradient silver border and keep whichever scores higher. A three-stage pipeline (generation on one GPU, conversion on CPU, selection on the other GPU) ran in notebooks but not on the submission server, so the stages ran in sequence.

**Observations and the unselected submission.** Landscapes were "near-perfect every time"; fashion lost detail in conversion; geometry was "almost hopeless", with trapezoids succeeding about 10% of the time across 12+ models. A submission that scored much higher on private but slightly lower on public, so they did not select it, rewrote prompts with a different format per text encoder: comma-separated keywords for CLIP, natural sentences for T5. Sending the same format to both had failed. In the comments raki21 adds that a hybrid switching to Janus Pro for abstract prompts worked, but the compute and VRAM paid back more when spent on selection.

**What it bought:** 0.71389, public 7th to private 10th. No component ablations are reported.

**Assessment.** The conversion work is the part to copy: point dropping and a parameter search against the byte cap are cheap, general and lift every candidate, and they are what Mikhail Golubchik singled out in the comments. Running the real evaluators for selection is accurate but buys only about 10 candidates per minute, against 64 for 1st and 28 for 5th, and the toy above shows that n matters when VQA is not pinned. The per-encoder prompt finding is a genuine, transferable result for any dual-encoder model (FLUX, SD3), and missing it by public-board selection is the classic shake-up lesson: on a noisy public split, pick the submission whose idea you believe in.

## 8. Ranks 11 to 20, and every writeup below

![The shared tracing step, used by 15 of 16 top-20 sources: a diffusion bitmap is quantised to a few colours, cut into contours per colour, and the polygons are added by size, centrality and simplicity until a byte budget (6,000 bytes for 1st place) is spent under the 10,000-byte cap (picture illustrative)](/imgs/blogs/kaggle-drawing-with-llms-solutions-17.webp)

**Train on the metric.** *12th, Rock* trained SD3.5 Medium with **Flow-GRPO**, the competition metric as reward, on 4,000 Gemini-written samples (4x H800): local score from about 0.72 to 0.77 after 500 steps, VQA rising more than aesthetic; private 0.73, his best checkpoint unsubmitted. See the [GRPO vs DPO vs PPO guide](/blog/machine-learning/large-language-model/grpo-vs-dpo-vs-ppo-decision-guide). *14th, phoenix^2* fine-tuned Lumina-Image-2.0 on 8.5k rasterised SVGs and selected with LLaVE-2B ([diffusion LoRA mechanics](/blog/machine-learning/deep-learning/fine-tuning-diffusion-models-with-lora)).

**What Rock's repository shows.** The [config](https://github.com/yanyanhuang/12th-Place-Solution-for-Kaggle-Drawing-with-LLMs/blob/b19c8fe69d7c4598a17149dd70738d12ec7e092d/config/dgx.py) trains at 512 pixels, 20 sampling steps, 16 images per prompt, KL weight 4e-4 and learning rate 3e-4; a comment puts 2,000 steps at about two days. Two points go beyond the writeup. The committed config warm-starts from a public [Flow-GRPO PickScore LoRA](https://huggingface.co/jieliu/SD3.5M-FlowGRPO-PickScore), not from plain SD3.5 Medium (I cannot prove the submitted run used this file). And the [reward](https://github.com/yanyanhuang/12th-Place-Solution-for-Kaggle-Drawing-with-LLMs/blob/b19c8fe69d7c4598a17149dd70738d12ec7e092d/flow_grpo/svg_eval.py) drops the OCR factor. The repository has no licence, so in pseudocode:

```console
reward(image):
    svg   = vtracer(image) + fixed nested-circle OCR decoy
    while bytes(svg) >= 10000: raise the speckle filter and retrace
    view  = the metric's image processing of the rendered svg
    return harmonic_mean(vqa(view, questions), aesthetic(view), beta=0.5)   # no OCR term
```

The policy therefore learns to draw images that survive tracing with the decoy already in place, which is the lossy-step idea of 4th and 9th with reinforcement learning instead of gradients.

**Faster sampling, better proxy.** *13th, Howard* ran FLUX.1-schnell with Nunchaku and regressed dummy-question scores onto real VQA (the notebook prints an ordinary least squares fit on 1,440 rows with R squared 0.20, so the "predicted VQA" explains a fifth of the variance; it submitted 9 one-step attempts per prompt). *15th, Mikhail Golubchik* split the description into three proxy questions. *16th, Coconut Tree on an Island* ran SDXL-Flash for up to 18 images in 30 seconds, sped the vectoriser 15x with cuML K-means, and reranked by aesthetic times SigLIP. *18th, chsh2* built his own vectoriser and ranked by ImageReward per noun. *19th, WXYZ123* found the converter the biggest factor and banked unused seconds for hard prompts. **No writeup:** 11th, 17th, 20th.

**What the 16th-place repository shows.** The [repository](https://github.com/bogoconic1/16th-place-kaggle-drawing-with-llms/blob/7ebe00067fbf397e92e85d93c8a30c3312a517c2/code/svg_generator.py) (Apache 2.0) is the deployed demo, not the exact submission, and the [submitted notebook](https://www.kaggle.com/code/yeoyunsianggeremie/16th-place-solution-sd-reranker-proxy-vqa) differs from it: the notebook loops for 36 seconds and sorts by aesthetic, while the repository runs 10 fixed attempts and ranks by aesthetic times SigLIP before asking VQA about the top five:

```python
ranked_scores = aesthetic_scores * siglip1_scores
sorted_indices = np.argsort(ranked_scores)[::-1]
for i, current_index in enumerate(sorted_indices[:5]):
    aesthetic_score, bitmap, svg = results[current_index][0], results[current_index][1], results[current_index][2]
    vqa_score, _, ocr_score = get_aes_and_ocr_score(svg, prompt, compute_aesthetic=False)
    score = metric.harmonic_mean(vqa_score, aesthetic_score, beta=0.5) * ocr_score
    if score >= best_score:
        best_score, best_svg = score, svg
```

The cheap pair screens all candidates and the expensive judge copy (about 3 s against 0.3 s for aesthetic, per the writeup) sees only five, a two-stage ranker worth copying. The repository's `generate_bitmap` also accepts a negative prompt and never passes it on, so do not read the demo as evidence about negative prompts.

**Below the top 20: seven writeups** (leaderboard ranks; three titles differ by a few places).

- *26th, Kawsar Hossain* fine-tuned SmolLM2-1.7B on about 10,000 Gemini- and Claude-written TIFA-format sets to write four questions per description, then picked among SDXL Flash candidates with PaliGemma 3B, behind a brightness-matched "L" decoy.
- *28th, WEXHICY* stacked community pieces (a DreamShaper SDXL Turbo vector fine-tune, Zhuang Jia's baseline, Rich Olson's decoy) and gained most from VTracer tuning, scour, precision reduction and pruning.
- *44th, Tâm Anh Nguyễn Duy* (titled 45th) grid-searched VTracer settings and picked the SVG closest to the bitmap by SSIM under 10 KB.
- *45th, SOTA is all you need* compared generators: DMD2's 4-step UNet was stable with about +0.02 from simple tuning; SDXL Flash hit 0.67 public but varied across resubmissions.
- *77th, Toshimitsu Kimura* (titled 79th) ran a Q6_K FLUX.1-schnell through stable-diffusion-cpp-python; over 55 seconds per first image left no time to optimise.
- *80th, Rich Olson* (titled 84th), whose baseline everyone forked: SDXL-Turbo at about 700 ms, a GPU K-means converter, a roughly 300-byte "o" decoy and two PaliGemma 10B questions, about 12 tries per prompt.
- *135th, GraphNINJAs* generated about 2,400 descriptions with AI, tuned generation per predicted category, and kept 3 of 417 pseudo-VQA questions by correlation with real VQA.

## 9. What the forum taught everyone

![Public to private rank for the top 20: the public top six became the private top six, 18th rose from public 45, 15th from 38 and 17th from 34, while 13th and 14th fell five places](/imgs/blogs/kaggle-drawing-with-llms-solutions-8.webp)

**The exploit arms race was public.** Bilzard's "Text Rendering: OCR-Exploit [LB=0.305]" started it on the launch metric: draw the description as glyphs, and a judge pretrained on OCR pairs matches text to text. His inversion-attack, "Text not present" and edge-pixel reports followed each metric change, and David Austin drove the aesthetic model to 0.7214 with border pixels alone. The host, Ryan Holbrook, answered with a two-question metric and then the final version. Even that fell to the lane gap.

**The baseline everyone forked.** Rich Olson's diffusion-to-SVG notebook (.507 on the pre-final metric) and his OCR decoy notebook are credited in the 4th, 9th, 26th, 28th, 44th and 135th writeups. taku_sid's GRPO-for-SVG notebook was the honest LLM path; nobody in the top 20 rode it to the end.

**Shake-up was small.** Ravi Ramakrishnan called the top 10% "nearly fully stable". The public top six became the private top six, reshuffled. Lower down, 18th climbed 27 places from public 45 and 15th climbed 23 from 38 (the top-20 synthesis names 15th the biggest riser; recounting, it is 18th). Writeups blamed seed and OCR noise: 16th's best private submission (0.717) rescored at 0.709 when resubmitted.

## 10. What did not work

Beyond what each section above reports, each with the reason given and my read of it:

- **An LLM writing SVG.** 14th fine-tuned Qwen2.5-VL-3B for two weeks without good results; the 6th-place deck puts zero-shot Qwen SVG at roughly 0.5 to 0.6, and Zhuang Jia's comparison put the best commercial model at 0.670. *Why it failed:* the model must produce coordinates for an image it never sees, and nothing in the loop corrects it within a minute. *Assessment:* a fair result for this budget, not a law; with render-and-critique loops and more time it may close, but here it was 0.12 behind and nobody in the top 20 shipped it.
- **diffvg in the final pipeline:** 2nd (the judge's augmentations are not differentiable, and their `pattern` and `translate` elements are unsupported), 5th (too unstable and slow) and 8th (a "Package Prediction Error"). *Assessment:* the failures were mostly packaging and runtime, not the idea; 3rd and 4th, who made it run, placed 3rd and 4th. If your deployment can install it, it is worth it.
- **ReNO-style latent optimisation** (nicer images, too slow) and **preference fine-tuning** (REFL, DPO): 5th. *Why:* 5th reports ReNO gave nicer images but was too slow for the per-prompt budget, since it runs many diffusion passes per description; the writeup gives no detail on why REFL and DPO did not help. *Assessment:* ReNO is a budget casualty; 4th's DRaFT, done offline, is the version of the idea that paid.
- **Generated questions at inference:** 5th, 9th and 16th; one generic question did at least as well. *Why:* a small LLM's guesses at the hidden TIFA questions add variance, and the judge's answer to "does this show the description" already integrates the details. *Assessment:* robust finding across three teams, with 15th's split-into-three-questions as the one counterexample; cheap to test either way.
- **Smaller proxies** than PaliGemma 10B-448: 5th and 16th. *Why:* the judge is PaliGemma 10B; a smaller sibling ranks images differently. *Assessment:* proxy fidelity beats proxy speed when the proxy is what selects; spend the VRAM there, as 10th also concluded.
- **Selection by more than aesthetic, more than 64 images:** 1st. *Why:* VQA was pinned by hidden text, so a noisy VQA estimate only added error, and best-of-n gains past 64 were inside public noise. *Assessment:* specific to their design; the toy in section 6 shows the same rule loses badly for anyone without the pin.
- **Moving the decoy per image:** 14th. *Why:* a fixed decoy is a known quantity for OCR; moving it reintroduces variance in what OCR reads. *Assessment:* small, but a reminder that a decoy is a calibration, not decoration.

## 11. Lessons that transfer

1. **A judge that sees two views of your output can be split.** OCR read a lightly processed copy, VQA a heavily processed one, and 1st and 2nd lived in the difference. Any evaluation that preprocesses differently per check has this gap.
2. **"Use the LLM" is not a strategy.** The best measured direct-SVG score was 0.670 against 0.791 for diffusion plus tracing. Use LLMs where they are strong: here, writing validation data and questions.
3. **Re-implement the judge, then optimise through it.** 3rd's differentiable preprocessing and 5th's aesthetic patch both came from owning a local copy of the metric.
4. **Train for convertibility, not just quality.** 4th rewarded images that survive vectorisation and 9th trained on pre-quantised images. Any pipeline with a lossy last step benefits.
5. **Best-of-n with a cheap proxy is the floor, and the budget is the ceiling.** 11 of 16 sources picked with a PaliGemma proxy; most engineering went into fitting more candidates into 60 seconds.
6. **Hosts: red-team a model-based metric before launch.** Three metric versions, a full rescore, and an exploit still decided the prizes.

If you enter one like this: read the metric source on day one and list every place two scorers see different inputs; run the real metric locally, then a fast re-implementation that agrees with it; spend the time budget on candidates; and decide early whether you will exploit the metric or optimise honestly, knowing a rescore can erase the first.

Same-wave posts: [Santa 2024](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2024-perplexity-puzzle-solutions), [Jigsaw Agile Community Rules](/blog/machine-learning/learn-from-kaggle/kaggle-jigsaw-agile-community-rules-solutions), [Make Data Count](/blog/machine-learning/learn-from-kaggle/kaggle-make-data-count-solutions), [Deep Past](/blog/machine-learning/learn-from-kaggle/kaggle-deep-past-akkadian-translation-solutions) and the [gpt-oss red-teaming findings](/blog/machine-learning/learn-from-kaggle/kaggle-gpt-oss-red-teaming-challenge-findings). The [FLUX deep-dive](/blog/machine-learning/image-generation/flux-architecture-deep-dive) explains the generator six of the top-20 sources chose.

## References

Ranks and scores are from the final private leaderboard (public rank in the scorecard); methods are from each team's own writeup, notebook, repo, model files or slides.

**Competition**

- [Drawing with LLMs overview](https://www.kaggle.com/competitions/drawing-with-llms)
- [SVG Image Fidelity metric notebook](https://www.kaggle.com/code/metric/svg-image-fidelity)
- [Metric update: VQA plus aesthetic](https://www.kaggle.com/competitions/drawing-with-llms/discussion/566429)
- [Metric update rollout](https://www.kaggle.com/competitions/drawing-with-llms/discussion/566981)
- [Metric details thread](https://www.kaggle.com/competitions/drawing-with-llms/discussion/567872)
- [Leaderboard dynamics](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581017)
- [Text Rendering: OCR-Exploit](https://www.kaggle.com/competitions/drawing-with-llms/discussion/565396)
- [Inversion attack](https://www.kaggle.com/competitions/drawing-with-llms/discussion/566160)
- [Text not present](https://www.kaggle.com/competitions/drawing-with-llms/discussion/567449)
- [Edge pixel v15](https://www.kaggle.com/competitions/drawing-with-llms/discussion/569825)
- [Edge pixel aesthetic](https://www.kaggle.com/competitions/drawing-with-llms/discussion/567487)
- [Rich Olson baseline thread](https://www.kaggle.com/competitions/drawing-with-llms/discussion/567633)
- [LLM SVG comparison](https://www.kaggle.com/competitions/drawing-with-llms/discussion/569847)
- [GRPO for SVG notebook thread](https://www.kaggle.com/competitions/drawing-with-llms/discussion/565980)
- [Follow-up on noise and text colour](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581016)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | new team name | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581027) | [code](https://www.kaggle.com/code/conormacamhlaoibh/new-team-name-1st-place-solution) · [metric-side GA](https://www.kaggle.com/code/huanligong/fork-of-ga-share2) | none |
| 2nd | move on | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581023) | [code](https://www.kaggle.com/code/takuji/2nd-place-solution-ocr-attack) · [metric copy](https://www.kaggle.com/code/guoooooooss/for-ocr-attack) | none |
| 3rd | CP GMs | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581024) | [submitted](https://www.kaggle.com/code/cnumber/fork-of-flux-baseline-75c113) · [cleaned](https://www.kaggle.com/code/cnumber/cp-gms-3rd-place-solution) | none |
| 4th | Kevin Clark | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581108) | [code](https://github.com/clarkkev/svg-diffusion) · [training](https://github.com/clarkkev/svg-diffusion/blob/6b0db3d40fdb50b24e0740b0c2d14097d9dd5843/draft.py) · [Colab](https://colab.research.google.com/drive/16N2tihVUed5zPqRYWIpuoVZz_wJbaOLj) · [submission](https://www.kaggle.com/code/kevlark/4th-place-solution-sd3-5m-draft-diffvg) | [LoRA weights](https://www.kaggle.com/models/kevlark/sd3.5med-lora-10b) |
| 5th | tomirol | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581128) | [code](https://github.com/matheuspf/draw) · [server](https://www.kaggle.com/datasets/tomirol/sdxlserver) · [patch search](https://github.com/matheuspf/draw/blob/fe22610f1cac5752c7dc3a51014fddbf80d3dc99/src/optimization/diffvg_aest_v2.py) | [patch files](https://www.kaggle.com/datasets/tomirol/aestsvg) |
| 6th | Grand Painting Artists | none | none | [slide deck](https://speakerdeck.com/rist/drawing-with-llms) |
| 7th | JJ | none | none | no writeup |
| 8th | Psiilu | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581095) | none | none |
| 9th | linrock | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581061) | [code](https://www.kaggle.com/code/linrock/9th-place-sdxl-lora-vqa-boost-aesthetics) | [LoRA variants](https://www.kaggle.com/models/linrock/sdxl-lora) |
| 10th | BERA | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581213) | none | none |
| 12th | Rock | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581034) | [code](https://github.com/yanyanhuang/12th-Place-Solution-for-Kaggle-Drawing-with-LLMs) · [config](https://github.com/yanyanhuang/12th-Place-Solution-for-Kaggle-Drawing-with-LLMs/blob/b19c8fe69d7c4598a17149dd70738d12ec7e092d/config/dgx.py) · [reward](https://github.com/yanyanhuang/12th-Place-Solution-for-Kaggle-Drawing-with-LLMs/blob/b19c8fe69d7c4598a17149dd70738d12ec7e092d/flow_grpo/svg_eval.py) | [starting LoRA](https://huggingface.co/jieliu/SD3.5M-FlowGRPO-PickScore) |
| 13th | Howard | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581032) | [code](https://www.kaggle.com/code/howarudo/13th-place-solution-flux-svg-scoring) | none |
| 14th | phoenix^2 | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581063) | none | none |
| 15th | Mikhail Golubchik | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581051) | none | none |
| 16th | Coconut Tree on an Island | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581094) | [code](https://github.com/bogoconic1/16th-place-kaggle-drawing-with-llms) · [generator](https://github.com/bogoconic1/16th-place-kaggle-drawing-with-llms/blob/7ebe00067fbf397e92e85d93c8a30c3312a517c2/code/svg_generator.py) · [submission](https://www.kaggle.com/code/yeoyunsianggeremie/16th-place-solution-sd-reranker-proxy-vqa) | none |
| 18th | chsh2 | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/582286) | none | none |
| 19th | WXYZ123 | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581012) | none | none |
| 26th | Kawsar Hossain | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581069) | [code](https://www.kaggle.com/code/kawchar85/sdxl-flash-img-svg) | none |
| 28th | WEXHICY | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581043) | [code](https://www.kaggle.com/code/wexhicy/dreamshaper-sdxl-trubo-svg) | none |
| 44th | Tâm Anh Nguyễn Duy | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581194) | none | none |
| 45th | SOTA is all you need | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/582242) | none | none |
| 77th | Toshimitsu Kimura | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581106) | [code](https://www.kaggle.com/code/toshimitsukimura/79th-place-solution-flux-1-schnell-vtracer-scour) | none |
| 80th | Rich Olson | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581175) | [code](https://www.kaggle.com/code/richolson/sdxl-turbo-svg-new-scoring-metric) | none |
| 135th | GraphNINJAs | [discussion](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581015) | none | none |

**Code and earlier work**

- [Rich Olson OCR decoy notebook](https://www.kaggle.com/code/richolson/let-s-defeat-ocr-easy-lb-boost)
- [diffvg](https://github.com/BachiLi/diffvg)

**Papers**

- [TIFA (Hu et al., 2023)](https://arxiv.org/abs/2303.11897)
- [PaliGemma 2 (Steiner et al., 2024)](https://arxiv.org/abs/2412.03555)
- [VQAScore (Lin et al., 2024)](https://arxiv.org/abs/2404.01291)
- [DRaFT (Clark et al., 2023)](https://arxiv.org/abs/2309.17400)
- [Flow-GRPO (Liu et al., 2025)](https://arxiv.org/abs/2505.05470)
- [ReNO (Eyring et al., 2024)](https://arxiv.org/abs/2406.04312)
- [DeepCache (Ma et al., 2023)](https://arxiv.org/abs/2312.00858)

**Related posts on this blog**

- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [LLM Prompt Recovery](/blog/machine-learning/learn-from-kaggle/kaggle-llm-prompt-recovery-solutions)
- [LLMs, you can't please them all](/blog/machine-learning/learn-from-kaggle/kaggle-llms-you-cant-please-them-all-solutions)
- [GRPO vs DPO vs PPO](/blog/machine-learning/large-language-model/grpo-vs-dpo-vs-ppo-decision-guide)
- [Fine-tuning diffusion models with LoRA](/blog/machine-learning/deep-learning/fine-tuning-diffusion-models-with-lora)
- [FLUX architecture deep-dive](/blog/machine-learning/image-generation/flux-architecture-deep-dive)
- [Santa 2024](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2024-perplexity-puzzle-solutions)
- [Jigsaw Agile Community Rules](/blog/machine-learning/learn-from-kaggle/kaggle-jigsaw-agile-community-rules-solutions)
- [Make Data Count](/blog/machine-learning/learn-from-kaggle/kaggle-make-data-count-solutions)
- [Deep Past](/blog/machine-learning/learn-from-kaggle/kaggle-deep-past-akkadian-translation-solutions)
- [gpt-oss red-teaming findings](/blog/machine-learning/learn-from-kaggle/kaggle-gpt-oss-red-teaming-challenge-findings)
