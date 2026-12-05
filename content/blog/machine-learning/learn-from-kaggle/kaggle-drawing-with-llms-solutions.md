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
readTime: 27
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
| 6 | Grand Painting Artists | 0.72474 | 5 (-1) | FLUX.1-schnell, EasyOCR text removal (unverified deck) | [slide deck](https://speakerdeck.com/rist/drawing-with-llms) |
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

**22 writeups found, all covered:** 19 on the competition's writeups tab plus 3 forum-only posts (12th, 19th, 28th). Fifteen are in the top 20 above; the other seven, 26th to 135th, get a sentence each in section 8. The 6th-place team wrote none; its approach comes from a Japanese slide deck by Rist Inc., read through a summary I could not check line by line, so treat every 6th-place detail in this post as **unverified**, including the attribution of the deck to that team (it lists no members). Four teams (7th, 11th, 17th, 20th) left nothing, and I do not guess at their methods.

## 5. The top-20 landscape

![Top-20 technique matrix: rows are techniques, columns are private ranks 1 to 20; filled cells are confirmed, empty cells are reported not used, grey cells are unknown, with a count of 16 sources on the right](/imgs/blogs/kaggle-drawing-with-llms-solutions-18.webp)

Read the matrix by rows. I recounted each row from its cells over the 16 sources (15 writeups plus the unverified 6th-place deck):

- **15 of 16** shipped a diffusion image traced into vectors. The exception, 2nd place, shipped mostly text. **0 of 16** shipped an LLM writing the SVG.
- **13 of 16** put an OCR decoy in a corner: "ZOK", "Zoe", "Z", "M", "+", "a", a circle.
- **12 of 16** minified SVG paths (relative coordinates, colour groups, scour or SVGO) to spend more of the 10 KB on shapes.
- **11 of 16** chose among candidates with a PaliGemma yes/no question as a VQA proxy; 4 used an embedding or reward model instead or as well (SigLIP for 3rd and 16th, LLaVE for 14th, ImageReward for 18th).
- **9 of 16** generated 8 or more candidates per prompt, and 9 put the aesthetic score into the selection rule.
- **6 of 16** re-implemented the metric's preprocessing locally (everyone else is unknown, not no), and 6 added a searched aesthetic patch, frame or border.
- **5 of 16** fine-tuned the generator; 2 of those (4th DRaFT, 12th Flow-GRPO) trained it against judge-like rewards.
- **2 of 16** shipped diffvg refinement (3rd and 4th), and **2 of 16** hid text from OCR (1st and 2nd).

The generator families split FLUX 6, SDXL family 5, SD3.5 Medium 3, Lumina 1.

**Table stakes.** Diffusion image, vectorise, compress hard, generate as many candidates as the minute allows, pick with a PaliGemma proxy, put a decoy in the corner. Almost everyone built on Rich Olson's public notebook: run the metric inside your own notebook and keep the best of several tries.

**What separated the top 5 from 6 to 20.** Each of the top five attacked the *judge* in one deliberate way beyond best-of-n: hidden text (1st, 2nd), shapes optimised through a differentiable copy of the preprocessing (3rd), judge-like rewards backpropagated into the generator (4th), a gradient-searched aesthetic patch (5th). The scores show it: a 0.026 cliff between 3rd and 4th, larger than the 0.019 between 6th and 15th.

**Contradictory findings.** One generic yes/no proxy question beat generated question sets for 4th, 5th, 9th and 16th, while 15th called splitting the description into three questions his main boost. diffvg was the core of 3rd and "worked amazingly well" for 4th, but failed for 2nd, 5th and 8th. Frames helped 6th, 9th and 10th and failed for 16th.

## 6. The winning solution, explained

![Anatomy of the 1st-place SVG on a 384-pixel canvas: a 3-letter decoy top left, the diffusion drawing at 40% size top centre, the description as text under a faint pixel pattern, and searched aesthetic artifacts around it, with the five-step pipeline alongside](/imgs/blogs/kaggle-drawing-with-llms-solutions-7.webp)

Conor Mac Amhlaoibh, huanligong and kenyeungtech, team "new team name", led public and private (0.79058). Their writeup summarises the method in five steps.

**Intuition.** The judge wants answers to its questions and a pretty picture. Text supplies nearly all the answers, if OCR does not punish it. So give the judge a small drawing for looks, hidden text for answers, and spend the rest of the canvas on whatever the aesthetic model loves.

**Step 1: 64 cheap images.** Segmind's SSD-1B, a distilled SDXL, at 384 by 384 and guidance 8, with the Tiny AutoEncoder for SDXL, a 12-step DPM-Solver multistep scheduler, DeepCache (`cache_interval=2`, `cache_branch_id=0`), and 32 images per T4: about 30 seconds single-threaded, the mode they shipped because of the Packages bug. The prompt begs for clip art ("flat vector illustration, flat color blocks, hard color boundaries, solid fills, clipart style ... vector art of {description}"), with a negative prompt against photorealism, gradients, text and frames.

**Step 2: trace to polygons.** Downsample, quantise to six colours, extract OpenCV contours per colour, simplify to polygons, rank paths by size, centrality and simplicity, and add them until 6,000 bytes. About 2.5 seconds for all 64.

**Step 3: compose the canvas.** Shrink the drawing to 40%, top centre. Put three visible characters top left; a search over three-letter strings found "ZOK" gave the best aesthetic with no VQA loss. Below the drawing, write the description without stopwords as compressed paths, under a 10 by 10 repeating pattern of single-pixel coloured squares at opacity .1. The team reports the text is hidden in the raw render and in OCR's lightly processed copy, and appears in the fully processed copy that VQA and the aesthetic model read. Then add artifacts found by genetic algorithm, hill climbing or trial: a 5 by 4 patch of coloured squares, green "KUZ", green "3Q3", grey "SSQ", and green "FRANCE XK ARTS" when space allows.

**Step 4: re-render through the judge's eyes** with their own faster re-implementation of the preprocessing, which "produces almost identical results".

**Step 5: keep the prettiest.** Return the SVG with the highest aesthetic score, aesthetic alone. The hidden text already pins VQA high for every candidate (~0.88 on validation), so looks are the only variable left; adding CLIP or VQA to the rule did not help.

The selection loop as an illustrative toy, not the team's code:

```python
# Illustrative toy of a best-of-n loop in the 1st-place style. Not the team's code.
def pick_svg(description, generate, to_svg, compose, render, preprocess, aesthetic, n=64):
    best_svg, best_aes = None, -1.0
    for image in generate(description, n=n):             # n diffusion images
        svg = compose(to_svg(image, byte_budget=6000),    # drawing at 40%
                      description)                        # + decoy, hidden text, artifacts
        aes = aesthetic(preprocess(render(svg)))          # judge-side view of the image
        if aes > best_aes:
            best_svg, best_aes = svg, aes
    return best_svg
```

A text-only fallback SVG covered timeouts.

## 7. The rest of the top 10, solution by solution

### 2nd: move on, 0.77776

![2nd place's lane gap on one word: in the lightly processed copy OCR reads, a dashed mask breaks the letters so only the uncovered "Zoe" registers; in the softened copy VQA reads, the dashes blur away and the description is legible (rendering illustrative)](/imgs/blogs/kaggle-drawing-with-llms-solutions-9.webp)

takuji, arsenypoyda, samson8, brianwilliamzhao and guoooooooss started with Stable Diffusion to SVG like everyone and stalled for a week. Then they reasoned from the metric: VQA weighs more than aesthetic, only text buys very high VQA, and "the penalty for OCR word count is applied before enhancement, while the VQA score is calculated after enhancement". So make text invisible before and visible after. A **dashed-line mask** over the text did it: OCR recognised only the uncovered letters. takuji hand-designed compact letters and masks that packed about 4,000 letters, with each word kept inside one column. That reached 0.652; everything after went into aesthetic. An A100 brute-forced the letters placed outside the mask over 15 prompts and found "Zoe", then came hearts, position tweaks, doubled short prompts and random inserted words. DiffVG failed on the non-differentiable augmentations. **What it bought:** 0.77776, 0.013 behind 1st, and a last-minute text-format rewrite kept them 0.008 ahead of 3rd. It is the purest metric attack in the top 20: almost no drawing.

### 3rd: CP GMs, 0.76947

![3rd place's loop: FLUX.1-schnell candidates traced by vtracer and filtered by SigLIP, then 200 Adam steps that push gradients from the aesthetic, SigLIP and MSE losses back through a differentiable copy of the judge's crop, JPEG, median, low-pass and bilateral steps into the SVG's control points and colours](/imgs/blogs/kaggle-drawing-with-llms-solutions-10.webp)

c-number and daiwakun did the opposite, and their title says it: "VQA/AES = 0.81/0.64", no text hack. FLUX.1-schnell drew 8 candidates from four prompt templates; vtracer traced them, with a binary search on input resolution to fit the cap; SigLIP so400m (the image tower inside PaliGemma 2) kept two, and a short trial optimisation picked one. Then the core: **pydiffvg** tuned path control points, fill and stroke colours and widths for 200 Adam steps against negative aesthetic, negative SigLIP similarity to the target bitmap, and MSE to it, all computed after `ImageProcessorTorch`, a differentiable (or straight-through) copy of every preprocessing step, including JPEG. **Why it worked here:** the judge never sees your SVG, only a softened, cropped, compressed render, so shapes tuned on the clean render are tuned for the wrong image. **What it bought:** the best honest score, 0.021 behind 1st, with the highest aesthetic on the iso-score chart; what it lacked was the VQA only text could buy.

### 4th: Kevin Clark, 0.74314

![Training the generator on the judge: 4th place's DRaFT-LV LoRA on SD3.5 Medium reported about +10% aesthetic, +5% VQA and +0.03 on the leaderboard; 12th place's Flow-GRPO run took local score from about 0.72 to 0.77 and local VQA from 0.82 to 0.91](/imgs/blogs/kaggle-drawing-with-llms-solutions-11.webp)

**What.** A LoRA on Stable Diffusion 3.5 Medium (T5 encoder dropped to save memory) trained by **DRaFT-LV**, which backpropagates a reward through the last sampling steps instead of using the noisy estimates RL or DPO rely on. **Why it fit.** Every part of this judge is a differentiable network, so its gradient is free information; and because vectorisation is lossy, one reward was minus the LPIPS distance between an image and its own SVG conversion. **How.** GPT-4o wrote 1,000 prompts with questions, in two stages (50 categories, then prompts). Rewards: HPSv2, PickScore, the competition aesthetic and the one-question proxy "Does the image show {prompt}?", faster and apparently better than real question sets. At inference: a heuristic converter after Rich Olson's, **diffvg** minimising L1 to the diffusion image ("worked amazingly well"), Rich Olson's decoy, about 60 seconds of generation per prompt (typically 5 or 6 candidates), and the highest proxy among those with OCR score 1. **What it bought:** about +10% aesthetic, +5% VQA, +0.03 on the board, and no more prompt engineering. His [repo](https://github.com/clarkkev/svg-diffusion) notes it was the only top-5 entry that did not attack the metric, which makes it the one to study if your metric will not move.

### 5th: tomirol, 0.73168

![5th place: three overlapping lanes (SDXL-turbo on one GPU, VTracer on the CPU, a PaliGemma 10B-448 proxy on the other GPU) yield 28 SVGs per prompt in about 55 seconds, and a gradient-found patch of about 3.5 KB lifts average aesthetic to about 0.7 (block widths illustrative)](/imgs/blogs/kaggle-drawing-with-llms-solutions-12.webp)

**What.** More candidates per minute than anyone, plus a universal patch for the aesthetic model. **Why it fit.** Best-of-n improves with n, so throughput is score; and a frozen aesthetic head reads every image the same way, so one patch lifts any drawing. **How.** Beam search over about 200 candidate prompts kept 20 or more; VTracer traced each in under 2 seconds to about 6 KB. The proxy followed the [VQAScore paper](https://arxiv.org/abs/2404.01291), P("Yes") against P("No") for "Does this image contain {description}?", and beat Qwen-2.5 question sets; PaliGemma 10B-448 beat every smaller variant. Diffusion on one GPU, VTracer on the CPU and the proxy on the other GPU ran as three processes: 28 SVGs per prompt in about 55 seconds. For the patch, gradient ascent through a differentiable copy of preprocessing, aesthetic and VQA tuned a roughly 100 by 100 pixel path patch over 150 background images, kept away from the edges because of random crops. **What it bought:** average aesthetic of about 0.7 from the patch alone, for about 3.5 KB; patches above 0.8 cost too much VQA. Public 4th, private 5th.

### 6th: Grand Painting Artists, 0.72474 (unverified)

![6th place's canvas per an unverified slide deck: a FLUX.1-schnell drawing whose stray text EasyOCR found and painted over, the largest of 16 colour clusters replaced by one background rectangle, a "Z" decoy bottom right, and a rounded frame in a searched colour](/imgs/blogs/kaggle-drawing-with-llms-solutions-13.webp)

**What.** FLUX.1-schnell at 384 pixels, chosen for prompt adherence, 9 candidates per description from two templates. **Why it fit.** A generator that draws its own text hands OCR a penalty, so they removed it: **EasyOCR** found text regions and filled them with the average colour. **How.** Encoding text once per prompt cut 9 images from 49.5 to 24.9 seconds. After vtracer, K-means grouped colours into 16 clusters and replaced the largest by one background rectangle, saving bytes for the subject; a "Z" decoy sat bottom right and a rounded frame took a searched colour. Selection added aesthetic, OCR fixed at 1.0 and a one-question proxy. **What it bought:** public 5th, private 6th. Every detail is from the [Rist Inc. deck](https://speakerdeck.com/rist/drawing-with-llms), which names no members.

### 7th: JJ, 0.72123

No writeup on the writeups tab, in forum titles or in comments. Climbed from public 15th.

### 8th: Psiilu, 0.71961

![8th place's self-distillation: across 16 earlier runs of prompted FLUX-schnell and SDXL, the best image per prompt by local score becomes training data for SDXL, which then draws 14 to 18 candidates picked by a one-question proxy (tiles illustrative)](/imgs/blogs/kaggle-drawing-with-llms-solutions-14.webp)

**What.** philippsinger and ilu000 fine-tuned SDXL on the best images from 16 prior runs of prompted FLUX-schnell and SDXL, ranked by local validation score. **Why it fit.** Best-of-n with a judge proxy is an expensive teacher; distilling its picks moves the whole generator, so every later candidate starts better. **How.** Both GPUs generated and scored in parallel; 14 to 18 images per sample; tuned VTracer plus `scour`; a "+" decoy; the proxy "Does this look like {prompt}?" with preprocessing cut to a median blur for speed. **What it bought:** public 11th to private 8th. In hindsight they named diffvg (killed by a "Package Prediction Error") as the missing piece.

### 9th: linrock, 0.71473

![9th place's LoRA data: images from FLUX dev and Hyper SDXL, quantised to 24 colours and filtered, keeping the top image per prompt by PaliGemma 2 VQA and aesthetic; below, frame variants on a green background found by differential evolution (renderings illustrative)](/imgs/blogs/kaggle-drawing-with-llms-solutions-15.webp)

**What.** An SDXL LoRA trained on images that already look traced. **Why it fit.** Trained on flat images, the generator draws what the tracer can keep, so less is lost at the 10 KB step. **How.** 1.5k LLM-written descriptions; images from FLUX dev and Hyper SDXL quantised to 24 colours and filtered, keeping the top image per prompt by PaliGemma 2 VQA and aesthetic; diffusers' LoRA script with offset noise 0.0357 so high-contrast images were learnable; SDXL at 8 steps, 768 pixels. Selection combined basic yes/no questions; differential evolution searched image modifications, and frames on green backgrounds did well. **What it bought:** a generator that beat every base model, community LoRA and prompt he tried; public 13th to private 9th. His verdict: no useful role for LLMs beyond data generation.

### 10th: BERA, 0.71389

![10th place: HyperSD cuts Flux.1-dev from 50 to 8 steps so a 4-bit pipeline fits one T4, and selection walks down the VQA-plus-aesthetic ranking past candidates that fail OCR to the first that passes (candidate scores illustrative)](/imgs/blogs/kaggle-drawing-with-llms-solutions-16.webp)

**What.** benbla and raki21 fitted the larger Flux.1-dev into one T4. **Why it fit.** A bigger generator follows prompts better, and a hard OCR gate in selection is cheap insurance. **How.** HyperSD LoRA for 8 steps instead of 50, Nunchaku, everything 4-bit: about 10 images in about 20 seconds. Then vtracer, point dropping within 2 pixels of a line, SVGO, and a binary search over vtracer parameters under 10,000 bytes; two "M" decoys, black and white. Selection walked down the VQA-plus-aesthetic ranking to the first candidate that passed OCR, then tried a gradient silver border. **What it bought:** public 7th, private 10th. An unselected submission that did better on private rewrote prompts per encoder: keywords for CLIP, sentences for T5.

## 8. Ranks 11 to 20, and every writeup below

![The shared tracing step, used by 15 of 16 top-20 sources: a diffusion bitmap is quantised to a few colours, cut into contours per colour, and the polygons are added by size, centrality and simplicity until a byte budget (6,000 bytes for 1st place) is spent under the 10,000-byte cap (picture illustrative)](/imgs/blogs/kaggle-drawing-with-llms-solutions-17.webp)

**Train on the metric.** *12th, Rock* trained SD3.5 Medium with **Flow-GRPO**, the competition metric as reward, on 4,000 Gemini-written samples (4x H800): local score from about 0.72 to 0.77 after 500 steps, VQA rising more than aesthetic; private 0.73, his best checkpoint unsubmitted. See the [GRPO vs DPO vs PPO guide](/blog/machine-learning/large-language-model/grpo-vs-dpo-vs-ppo-decision-guide). *14th, phoenix^2* fine-tuned Lumina-Image-2.0 on 8.5k rasterised SVGs and selected with LLaVE-2B ([diffusion LoRA mechanics](/blog/machine-learning/deep-learning/fine-tuning-diffusion-models-with-lora)).

**Faster sampling, better proxy.** *13th, Howard* ran FLUX.1-schnell with Nunchaku and regressed dummy-question scores onto real VQA. *15th, Mikhail Golubchik* split the description into three proxy questions. *16th, Coconut Tree on an Island* ran SDXL-Flash for up to 18 images in 30 seconds, sped the vectoriser 15x with cuML K-means, and reranked by aesthetic times SigLIP. *18th, chsh2* built his own vectoriser and ranked by ImageReward per noun. *19th, WXYZ123* found the converter the biggest factor and banked unused seconds for hard prompts. **No writeup:** 11th, 17th, 20th.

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

Beyond what each section above reports:

- **An LLM writing SVG.** 14th fine-tuned Qwen2.5-VL-3B for two weeks without good results; the 6th-place deck (unverified) puts zero-shot Qwen SVG at roughly 0.5 to 0.6.
- **diffvg in the final pipeline:** 2nd, 5th (too unstable and slow) and 8th.
- **ReNO-style latent optimisation** (nicer, too slow) and **preference fine-tuning** (REFL, DPO): 5th.
- **Generated questions at inference:** 5th, 9th and 16th; one generic question did at least as well.
- **Smaller proxies** than PaliGemma 10B-448: 5th and 16th.
- **Selection by more than aesthetic, more than 64 images:** 1st. **Moving the decoy per image:** 14th.

## 11. Lessons that transfer

1. **A judge that sees two views of your output can be split.** OCR read a lightly processed copy, VQA a heavily processed one, and 1st and 2nd lived in the difference. Any evaluation that preprocesses differently per check has this gap.
2. **"Use the LLM" is not a strategy.** The best measured direct-SVG score was 0.670 against 0.791 for diffusion plus tracing. Use LLMs where they are strong: here, writing validation data and questions.
3. **Re-implement the judge, then optimise through it.** 3rd's differentiable preprocessing and 5th's aesthetic patch both came from owning a local copy of the metric.
4. **Train for convertibility, not just quality.** 4th rewarded images that survive vectorisation and 9th trained on pre-quantised images. Any pipeline with a lossy last step benefits.
5. **Best-of-n with a cheap proxy is the floor, and the budget is the ceiling.** 11 of 16 sources picked with a PaliGemma proxy; most engineering went into fitting more candidates into 60 seconds.
6. **Hosts: red-team a model-based metric before launch.** Three metric versions, a full rescore, and an exploit still decided the prizes.

If you enter one like this: read the metric source on day one and list every place two scorers see different inputs; run the real metric locally, then a fast re-implementation that agrees with it; spend the time budget on candidates; and decide early whether you will exploit the metric or optimise honestly, knowing a rescore can erase the first.

Same-wave posts: [Santa 2024](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2024-perplexity-puzzle-solutions), [Jigsaw Agile Community Rules](/blog/machine-learning/learn-from-kaggle/kaggle-jigsaw-agile-community-rules-solutions), [Make Data Count](/blog/machine-learning/learn-from-kaggle/kaggle-make-data-count-solutions), [Deep Past](/blog/machine-learning/learn-from-kaggle/kaggle-deep-past-akkadian-translation-solutions) and the [gpt-oss red-teaming findings](/blog/machine-learning/learn-from-kaggle/kaggle-gpt-oss-red-teaming-challenge-findings). The [FLUX deep-dive](/blog/machine-learning/image-generation/flux-architecture-deep-dive) explains the generator six of the top-20 sources chose.

## 12. References

**Competition**

- [Drawing with LLMs, overview](https://www.kaggle.com/competitions/drawing-with-llms)
- [SVG Image Fidelity metric notebook](https://www.kaggle.com/code/metric/svg-image-fidelity)
- Metric updates: [566429](https://www.kaggle.com/competitions/drawing-with-llms/discussion/566429), [566981](https://www.kaggle.com/competitions/drawing-with-llms/discussion/566981), [567872](https://www.kaggle.com/competitions/drawing-with-llms/discussion/567872)
- [Leaderboard dynamics (581017)](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581017)

**Writeups by rank**

- 1st, new team name: [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581027)
- 2nd, move on: [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581023)
- 3rd, CP GMs: [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581024)
- 4th, Kevin Clark: [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581108)
- 5th, tomirol: [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581128)
- 6th, Grand Painting Artists (unverified): [Rist Inc. slide deck](https://speakerdeck.com/rist/drawing-with-llms)
- 8th, Psiilu: [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581095)
- 9th, linrock: [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581061)
- 10th, BERA: [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581213)
- 12th, Rock: [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581034)
- 13th, Howard: [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581032)
- 14th, phoenix^2: [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581063)
- 15th, Mikhail Golubchik: [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581051)
- 16th, Coconut Tree on an Island: [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581094)
- 18th, chsh2: [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/582286)
- 19th, WXYZ123: [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581012)
- 26th, Kawsar Hossain: [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581069)
- 28th, WEXHICY (forum post): [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581043)
- 44th, Tâm Anh Nguyễn Duy (titled 45th): [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581194)
- 45th, SOTA is all you need: [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/582242)
- 77th, Toshimitsu Kimura (titled 79th): [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581106)
- 80th, Rich Olson (titled 84th): [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581175)
- 135th, GraphNINJAs: [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581015)

**Code**

- [1st place notebook](https://www.kaggle.com/code/conormacamhlaoibh/new-team-name-1st-place-solution)
- [2nd place notebook: OCR attack](https://www.kaggle.com/code/takuji/2nd-place-solution-ocr-attack)
- [4th place repo: svg-diffusion](https://github.com/clarkkev/svg-diffusion)
- [5th place repo: draw](https://github.com/matheuspf/draw)
- [9th place notebook: SDXL LoRA, VQA boost, aesthetics](https://www.kaggle.com/code/linrock/9th-place-sdxl-lora-vqa-boost-aesthetics)
- [12th place repo](https://github.com/yanyanhuang/12th-Place-Solution-for-Kaggle-Drawing-with-LLMs)
- [13th place notebook: FLUX SVG scoring](https://www.kaggle.com/code/howarudo/13th-place-solution-flux-svg-scoring)
- [16th place repo](https://github.com/bogoconic1/16th-place-kaggle-drawing-with-llms)
- [Rich Olson OCR decoy notebook](https://www.kaggle.com/code/richolson/let-s-defeat-ocr-easy-lb-boost)
- [Rich Olson SDXL-Turbo to SVG notebook (80th)](https://www.kaggle.com/code/richolson/sdxl-turbo-svg-new-scoring-metric)
- [26th place inference notebook](https://www.kaggle.com/code/kawchar85/sdxl-flash-img-svg)
- [28th place notebook](https://www.kaggle.com/code/wexhicy/dreamshaper-sdxl-trubo-svg)
- [77th place notebook](https://www.kaggle.com/code/toshimitsukimura/79th-place-solution-flux-1-schnell-vtracer-scour)
- [diffvg](https://github.com/BachiLi/diffvg)

**Papers and other sources**

- [TIFA: text-to-image faithfulness by question answering](https://arxiv.org/abs/2303.11897)
- [PaliGemma 2](https://arxiv.org/abs/2412.03555)
- [VQAScore: evaluating text-to-visual generation with image-to-text generation](https://arxiv.org/abs/2404.01291)
- [DRaFT: directly fine-tuning diffusion models on differentiable rewards](https://arxiv.org/abs/2309.17400)
- [Flow-GRPO: training flow matching models via online RL](https://arxiv.org/abs/2505.05470)
- [ReNO: reward-based noise optimisation](https://arxiv.org/abs/2406.04312)
- [DeepCache](https://arxiv.org/abs/2312.00858)
- Forum: [OCR exploit (565396)](https://www.kaggle.com/competitions/drawing-with-llms/discussion/565396), [inversion attack (566160)](https://www.kaggle.com/competitions/drawing-with-llms/discussion/566160), [text not present (567449)](https://www.kaggle.com/competitions/drawing-with-llms/discussion/567449), [edge pixel v15 (569825)](https://www.kaggle.com/competitions/drawing-with-llms/discussion/569825), [edge pixel aesthetic (567487)](https://www.kaggle.com/competitions/drawing-with-llms/discussion/567487), [Rich Olson baseline (567633)](https://www.kaggle.com/competitions/drawing-with-llms/discussion/567633), [LLM SVG comparison (569847)](https://www.kaggle.com/competitions/drawing-with-llms/discussion/569847), [GRPO notebook thread (565980)](https://www.kaggle.com/competitions/drawing-with-llms/discussion/565980)
