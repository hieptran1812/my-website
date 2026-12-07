---
title: "MAP Charting Student Math Misunderstandings on Kaggle: how the top 20 classified misconceptions when label noise was the ceiling"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "A synthesis of the top-20 MAP solutions: why the winner made one submission all competition, how a shared-prefix attention mask and INT8 kernels put two 32B models on a pair of T4s, what synthetic explanations and soft labels bought, and why 0.00171 separated 1st from 20th."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "text-classification", "label-noise", "map-at-k", "quantization", "lora", "knowledge-distillation", "ensembling", "education"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 27
---

> **TL;DR.** Winner: **tascj, solo, private MAP@3 0.94919**, 14th on the public leaderboard, with exactly **one submission** in three months. Decisive lever: **model fit.** He fully fine-tuned Qwen3-32B and GLM-Z1-32B as "suffix classifiers" that score only the 8 to 12 labels a question can take, then ran 32B models on two T4s with INT8 kernels and layer-by-layer weight streaming. The lesson: when labels are noisy and the top 20 sit inside 0.00171 of each other, the team with a validation signal it can trust beats the teams chasing the public leaderboard. Every top-20 writeup that named a backbone used a Qwen-family model; what separated the very top was scoring only the question's candidate labels and spending systems work to afford 32B.

![The five-lever strip with Model fit lit as decisive and Metric insight half-lit](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-1.webp)

The strip above is the series' mental model: five places a Kaggle LLM competition can be won. MAP was won on **model fit**, with **metric insight** half-lit: the test set uses the same 15 questions as train, so half of each label is free and the rest is a short per-question list. Data, the lever that decided [DAIGT](/blog/machine-learning/learn-from-kaggle/kaggle-detect-ai-generated-text-solutions) and the sibling [Eedi misconception competition](/blog/machine-learning/learn-from-kaggle/kaggle-eedi-mining-misconceptions-solutions), helped the 2nd and 7th place teams but not the winner.

MAP ran from 2025-07-10 to 2025-10-15, hosted by Vanderbilt University and The Learning Agency on Eedi diagnostic questions: 1,857 teams, 2,175 competitors, 39,742 submissions, USD 55,000 across six places. The notebook format is explained in the series opener, [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work).

## 1. The task in 60 seconds

A student answers a multiple-choice maths question and writes a sentence or two explaining why. Annotators tag the explanation. Your model reproduces the tag. It sounds like a weekend text-classification project, and it turned into a three-month fight over the fourth decimal place.

![The notebook budget: two T4 GPUs, nine hours, internet off, about 16,000 hidden rows split half public and half private, 36,696 training rows over 15 questions](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-2.webp)

The budget card sets the physics: **two NVIDIA T4s**, at most **9 hours**, **internet off**, about **16,000 hidden rows** scored **50% public, 50% private**. The T4 is the binding constraint. It has no bfloat16 support, and the 1st-place writeup measured an unstable **~20 TFLOPS** of FP16 in practice against **65** on the datasheet. Training happens anywhere; the winner used one A100 80GB or an RTX Pro 6000 Blackwell.

Training data is **36,696 rows** (13th place's count; the winner deduplicated to 35,960) over only **15 QuestionIds**, and Chris Deotte showed early that the test set uses the same 15. Each question has just 2 to 5 possible misconceptions.

![A triangle split into nine small triangles with six shaded, the question and four choices, two student cards with their labels, and the anatomy of the label False_Misconception:WNB](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-3.webp)

The redrawn sample appears in several writeup prompts. "What fraction of the shape is not shaded?" A triangle is cut into 9 equal small triangles, 6 shaded; the answer is 1/3. A student who picks 1/3 and writes "There is 9 triangles and 3 aren't shaded" is tagged `True_Correct:NA`. A student who picks 3/6 and writes "3 of the triangles are not shaded and 6 are shaded so therefore it is 3/6" compares part to part instead of part to whole, the `WNB` misconception, so the label is `False_Misconception:WNB`.

| Label part | Values | Who decides it |
| --- | --- | --- |
| `True` / `False` | was the chosen answer right? | the answer key, so **derivable by rule** |
| `Correct` / `Misconception` / `Neither` | what the explanation shows | the annotator, the hard part |
| misconception name | `WNB`, `Incomplete`, ... or `NA` | the annotator, from a short per-question list |

That gives **65 combined labels**, or **37** once True/False is added back by rule. For the triangle question the candidate set seen in train is four: `Correct`, `Neither`, `Misconception:Incomplete`, `Misconception:WNB`. Nearly every top-20 team exploited that structure.

## 2. The metric, with a worked toy score

You submit up to three ranked guesses per row. A hit at guess $k$ scores $1/k$, a miss scores 0, averaged over rows:

$$
\mathrm{MAP@3} = \frac{1}{N}\sum_{i=1}^{N} \sum_{k=1}^{3} \frac{\mathbb{1}[\hat{y}_{i,k} = y_i]}{k}
$$

where $N$ is the number of rows, $y_i$ the true label of row $i$ and $\hat{y}_{i,k}$ your $k$-th guess.

![Four toy rows with the true label at guess 1, 2, 3 and missing, scoring 1, one half, one third and zero for a mean of 0.458, plus the 0.00091 gap between 1st and 6th translated into about 15 rows](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-4.webp)

The toy scores four rows at 1, 0.5, 0.333 and 0, a mean of **0.458**. Now the real leaderboard through the same lens: the private set is about 8,000 rows, so moving one row's true label from guess 2 to guess 1 adds 0.5 / 8,000 = **0.0000625**. The gap between 1st (0.94919) and 6th (0.94828) is **0.00091**, about **15 rows** making that move. Six prize places were decided by the equivalent of 15 student explanations.

Guesses 2 and 3 are not wasted: `Correct` and `Neither` are plausible for almost any row, so an unsure model still banks half a point. The fight is over rare misconceptions ranked 4th or lower. The toy below (illustrative, not any team's code) shows the cheapest fix the top 20 used: zero every label never seen with this question.

```python
# Illustrative toy, NOT any team's code: MAP@3 plus the per-question label mask.
import numpy as np

LABELS = ["Correct:NA", "Neither:NA", "Misconception:Incomplete",
          "Misconception:WNB", "Misconception:Additive", "Misconception:Duplication"]
# Labels ever seen with this QuestionId in train (the 4th-place candidate set).
SEEN = {"q_triangle": {"Correct:NA", "Neither:NA",
                       "Misconception:Incomplete", "Misconception:WNB"}}

def map_at_3(truth, ranked):
    """Mean over rows of 1/position of the true label in the top 3, else 0."""
    score = 0.0
    for t, guesses in zip(truth, ranked):
        for pos, g in enumerate(guesses[:3], start=1):
            if g == t:
                score += 1.0 / pos
                break
    return score / len(truth)

def top3(probs, qid=None):
    p = probs.copy()
    if qid is not None:                       # zero labels never seen for this question
        p *= np.array([lab in SEEN[qid] for lab in LABELS], dtype=float)
    return [LABELS[i] for i in np.argsort(-p)[:3]]

truth = ["Correct:NA", "Misconception:WNB", "Neither:NA", "Misconception:Incomplete"]
probs = np.array([
    [0.70, 0.20, 0.05, 0.03, 0.01, 0.01],    # easy: right at guess 1
    [0.10, 0.30, 0.05, 0.25, 0.28, 0.02],    # WNB at guess 3, behind an impossible label
    [0.45, 0.30, 0.10, 0.05, 0.05, 0.05],    # Neither at guess 2
    [0.30, 0.25, 0.12, 0.08, 0.05, 0.20],    # Incomplete at 4th behind an impossible label
])
raw = [top3(p) for p in probs]
masked = [top3(p, "q_triangle") for p in probs]
print("raw    MAP@3 =", round(map_at_3(truth, raw), 4))   # 0.4583
print("masked MAP@3 =", round(map_at_3(truth, masked), 4)) # 0.5833
```

Masking promotes WNB from guess 3 to 2 and pulls Incomplete into the top 3, lifting the toy from 0.4583 to 0.5833. On real data the gain is far smaller, because a good model rarely ranks an impossible label high, but at a 0.00091 spread "far smaller" still decides medals.

## 3. What made it hard

None of the three hard parts was the model's reading ability.

**Label noise set a ceiling.** Deotte's forum thread asked whether public LB 0.950 was a "resistance level", and no team reached 0.955 public. The winner writes that validation scores "vary a lot using different seeds", mostly because of `Neither` labels; 13th place calls the labels "subjective with inconsistent annotation". There were outright errors too: 12 rows of QuestionId 31778 marked `True` for answer 9 when the answer is 6. Once a model agrees with the annotators as often as they agree with themselves, extra capacity learns noise. [Finding label noise](/blog/machine-learning/debugging-training/garbage-in-finding-label-noise) is the debugging companion.

**Small models were already close.** Deotte's threads showed a 1B encoder (Ettin) at public 0.940 to 0.942, near a Gemma2-9B baseline. The medal zone lived in the last 1% of the score range.

**The public leaderboard showed three decimals and was noisy anyway.** Seed noise of about ±0.002 (13th place's measurement) swamped most real improvements.

![Dumbbell chart of public rank versus private rank for the top 20, with tascj rising from 14 to 1, Kelvin from 99 to 20, and iws falling from 3 to 13](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-5.webp)

Ranks moved a lot while scores barely moved. The public 1st finished 3rd; iws fell from 3rd to 13th, RAG from 5th to 17th; Kelvin rose from 99th to 20th. The winner climbed from 14th, and the leaderboard API confirms the folk tale: **tascj made 1 submission**, about 5.5 hours before the deadline, against 202 for 2nd place and 286 for 3rd.

## 4. The top-20 scorecard

Scores and ranks come from Kaggle's leaderboard API; ties (9/10, 11/12) keep API order. Ranks 1 to 13 took gold.

| Rank | Team | Private | Public rank | Key idea | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | tascj | 0.94919 | 14 | Suffix classification, shared-prefix mask; full FT Qwen3-32B + GLM-Z1-32B; W8A8 + layer-wise T4 inference | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/1st-place-solution) |
| 2 | looking for remote job | 0.94890 | 2 | 80k LLM-written rows for rare labels; soft labels from 4 teachers | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/map2025-private-and-public-2nd) |
| 3 | monsaraida & Masaya | 0.94866 | 1 | Regularised Qwen3-14B classifier + Qwen2.5 CausalLM over the question's options | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/3rd-place-solution) |
| 4 | THLUO | 0.94835 | 13 | Pointwise Yes/No reranker with few-shot examples per candidate | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/4th-place-solution-single-model-pb-0-948-lb-0-951) |
| 5 | Naoism | 0.94830 | 24 | Diversity ensemble of 7B to 14B models, two from public notebooks | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/5th-place-solution) |
| 6 | Manan Jhaveri | 0.94828 | 22 | 37-class "Qwen-semble"; pseudo-labelled duplicates | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/mananjhaveri-map-6th-place-solution) |
| 7 | S T I T Y | 0.94820 | 10 | Label-token logits; ~50k synthetic rows; 32B soft labels | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/private-7th-public-10th-place-solution) |
| 8 | Takashi Someya | 0.94818 | 18 | Reconstructed a to d options; symbol labels; 50 models | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/8th-place-solution) |
| 9 | kanto-kaggler | 0.94801 | 28 | Two 32B CausalLMs x 5 folds, added label tokens, AWQ | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/9th-place-solution) |
| 10 | Liwen Zheng | 0.94801 | 17 | 15 classifiers; focal + smoothed CE; head served via vLLM embed | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/10th-place-solution) |
| 11 | sayoulala | 0.94797 | 4 | unknown | no writeup |
| 12 | Eisuke Okuda | 0.94797 | 19 | 14B students distilled from 72B teachers; rubric-based CV | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/12th-place-solution) |
| 13 | iws | 0.94792 | 3 | Classifier + listwise 32B/72B; chosen on synthetic holdout | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/map-competition-13th-place-gold-medal-solution) |
| 14 | AnnieGo & kyoumonemui | 0.94790 | 20 | unknown | no writeup |
| 15 | You've Already Won | 0.94786 | 12 | Qwen3 + Phi-4 family; shared Neither label | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/15th-place-solution-writeup) |
| 16 | Takoi | 0.94775 | 7 | unknown | no writeup |
| 17 | RAG | 0.94767 | 5 | unknown | no writeup |
| 18 | Chris Deotte | 0.94756 | 9 | "Pyramid" cascade; ~1,000 models trained | [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/18th-place-pyramid-ensemble) |
| 19 | Hacker | 0.94752 | 70 | unknown | no writeup |
| 20 | Kelvin | 0.94748 | 99 | unknown | no writeup |

Fourteen of the twenty published a writeup. For the other six we know scores and nothing about methods.

## 5. The top-20 landscape

![Technique matrix: twenty rank columns with six shaded as no writeup, eleven technique rows, and per-row counts such as 13 of 13 known used a Qwen model and 2 of 14 used an uncertainty cascade](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-6.webp)

The matrix recounts eleven techniques across the 14 writeups. A "?" means the writeup does not say and is excluded from the denominator: "8 of 9 known" means 8 used it, 1 did not, 5 were silent.

**Table stakes.** Every team that named a backbone used a **Qwen-family model** (13 of 13 known). **Quantised inference** was universal where stated (9 of 9), **vLLM** nearly so (9 of 11). Most fine-tuned with **LoRA or QLoRA** at learning rates of 1e-4 to 2e-4 for 1 to 4 epochs; only 4 of 13 known did full fine-tuning anywhere. And they exploited the shared questions: 9 of 13 known derived True/False by rule, and 8 of 9 scored only the labels the question can take.

**What separated the top 5 from 6 to 20.** With 0.00091 between 1st and 6th, read these as tendencies.

| Pattern | Top 5 | Ranks 6 to 20 |
| --- | --- | --- |
| Formulation | 1st suffix classification, 3rd per-question options, 4th pointwise reranker: **only the question's candidates** are scored | mostly 37- or 65-way classifiers or label-token CausalLMs |
| Model size | 1st to 4th all had a 32B+ member | 6th, 8th, 12th took gold at 14B or smaller |
| Noise handling | soft labels (2nd, 4th) or regularisation plus multi-seed validation (1st, 3rd) | ensembles of standard classifiers |
| Exception | 5th: nothing above 14B, a diversity ensemble picked on public LB | |

**Contradictions.** Showing the other answer choices in the prompt was worth +0.003 to +0.004 for Masaya (3rd) and appears in the 1st, 2nd, 7th, 8th, 13th and 18th place prompts, yet **lowered** the leaderboard for 15th and did nothing for 12th. LLM-written training data was central for 2nd and 7th, worth at most ~0.001 for 8th, and dropped by 12th, 13th and 18th. Rerankers were 4th place's whole solution and failed for 9th and 10th. Qwen2.5 beat Qwen3 for 9th and 13th; the reverse held for 15th. At this noise level, one team's ablation is one sample, not a finding.

## 6. The winning solution, explained

tascj's writeup is short; three ideas are worth rebuilding.

### 6.1 Suffix classification: score the candidates, not the vocabulary

You do not need the model to *generate* a label; you need it to *compare* 8 to 12 known candidates. Build one prompt, the "prefix": question, choices, correct answer, the question's common misconceptions, the student's answer and explanation. Append each candidate label as a "suffix" in submission format, such as `False_Correct:NA`. The last token's hidden state goes through `Linear(hidden, 1)`, giving one logit per candidate; softmax and cross-entropy over the candidates is the loss.

Run naively, that encodes the long prefix once per candidate. tascj packs one sequence, `prefix ++ suffix0 ++ suffix1 ++ ...`, with a FlexAttention mask so each suffix token sees the prefix and its own earlier tokens, never another suffix.

![A ten-by-ten attention mask: four prefix tokens lower-triangular, three two-token suffixes that each see the full prefix and themselves but not each other, with the last token of each suffix feeding a linear scorer](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-7.webp)

A suffix row is filled across the prefix columns and its own diagonal block, empty over other suffixes. The writeup's rule is causal AND (same suffix OR key is prefix) AND same document. As a boolean matrix (illustrative toy, with an assumed 300-token prefix for the cost line):

```python
# Illustrative toy, NOT the 1st-place code: the shared-prefix suffix mask as a boolean matrix.
import numpy as np

def suffix_mask(prefix_len, suffix_lens):
    # suffix_id = -1 for prefix tokens, i for tokens of candidate suffix i
    suffix_id = np.array([-1] * prefix_len +
                         [i for i, n in enumerate(suffix_lens) for _ in range(n)])
    q = np.arange(len(suffix_id))[:, None]   # query positions (rows)
    k = np.arange(len(suffix_id))[None, :]   # key positions (columns)
    causal = q >= k
    key_is_prefix = suffix_id[None, :] == -1
    same_suffix = suffix_id[:, None] == suffix_id[None, :]
    return causal & (same_suffix | key_is_prefix)

prefix_len, suffix_lens = 4, [2, 2, 2]
m = suffix_mask(prefix_len, suffix_lens)
for row in m.astype(int):
    print("".join("#" if x else "." for x in row))

# Score positions: the last token of each suffix feeds Linear(hidden, 1).
ends = np.cumsum([prefix_len] + suffix_lens)[1:] - 1
print("score tokens:", ends.tolist())          # [5, 7, 9]

# Cost: packed sequence vs one full sequence per candidate (12 candidates, 300-token prefix).
P, S, C = 300, 6, 12
print("tokens packed:", P + C * S, " tokens unpacked:", C * (P + S))   # 372 vs 3672
```

The printed mask matches the figure, and the last line is the point: about 10x fewer tokens at 12 candidates under these assumed lengths. Two side effects matter as much as speed. The model can never put mass on a label the question cannot take, so the section 2 mask is built into the architecture. And every candidate is scored by the same head, so a rare misconception gets the same treatment as `Correct` instead of being one of 65 output rows the softmax barely trains.

### 6.2 Validation you can trust: seeds, loss, and one submission

The winner calls this "the most critical aspect of this competition". Single-seed validation was "highly unstable and misleading". He ran 5 folds x 5 seeds with Qwen3-8B, found a 3-seed ensemble stable, and from then on judged every idea on the **hardest fold** with a **3-seed ensemble**, trusting **loss** over MAP@3 when they disagreed.

![Dot chart of single-seed and 3-seed MAP@3 for seven models from 7B to 32B, with seed spread as wide as a model-size step and the two-family 32B ensemble at 0.9496](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-8.webp)

DeepSeek-R1-Distill-Qwen-14B's three seeds span 0.9421 to 0.9450, a **0.0029** spread, larger than the 3-seed gap between Qwen3-8B (0.9455) and Qwen3-32B (0.9484). One seed can tell you a 14B is worse than a 7B; three seeds give a clean ladder, and mixing two 32B families (0.9496) beats either alone. Multi-seed ensembles were also "much better" than multi-fold ones, so the final models trained on full data with 3 seeds each. With that yardstick the public leaderboard had nothing to add, which is why one submission was enough. [Cross-validation done wrong](/blog/machine-learning/debugging-training/cross-validation-done-wrong) is the general version of this argument.

Training was full-parameter, `epoch=1, batch_size=32, learning_rate=1e-5`, using his own `offload_adam` (built during the [WSDM Cup](/blog/machine-learning/learn-from-kaggle/kaggle-wsdm-cup-multilingual-arena-solutions)) to fit a 32B fine-tune on one 80 GB GPU; [DeepSpeed ZeRO and offload](/blog/machine-learning/distributed-training/deepspeed-zero-and-offload) covers the idea at cluster scale. An auxiliary SFT loss on label justifications written by Qwen3-235B-A22B-Thinking helped R1-Distill-7B, not Qwen3-8B; he rates it marginal.

### 6.3 Two 32B models on two T4s

The plan was six 32B models (two families x three seeds) on hardware that cannot hold one in FP16.

- **Compute.** Short prefill-only workloads are dominated by `nn.Linear`. LMDeploy's W8A8 INT8 kernels sustained **40+ TFLOPS** on the T4 against ~20 for FP16, so every model was SmoothQuant-quantised (alpha 0.75) with ensemble validation "almost identical". [SmoothQuant and activation quantisation](/blog/machine-learning/edge-ai/llm-quantization-activations-smoothquant-kv-cache) explains the alpha.
- **Memory.** Keep 2 transformer layers on the GPU and overlap computing layer k with loading layer k+1 from disk, feeding 640 samples per forward (40 micro-batches of 16).

About **65 minutes** for 16,000 rows; prefix caching, never implemented, could have halved it. The cautionary tale: Kaggle's `/tmp` is copy-on-write with a cap, so deleted files free no space. Layer checkpoints there crashed his runs, and only **4 of the 6** models made the final ensemble.

## 7. 2nd and 3rd in depth

### 2nd: looking for remote job (HZM and Baiph), denoise with soft labels

2nd on both leaderboards. Their framing: an easy classification scored by a ranking metric, so labels are ambiguous and the job is to **denoise**.

![2nd place: a hard one-hot label versus a soft label averaged from four teachers](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-9.webp)

HZM's best private single model took four steps. Commercial LLMs (GPT-4, GPT-5, Claude Sonnet, Gemini, Seed, Doubao) wrote **80k** explanations for the 30-plus thin labels, each prompted with contrastive examples of the same misconception on the same and a different problem, under both `True_` and `False_`. Four teachers (Phi-4-reasoning-14B, Qwen3-32B, Mistral-12B, Qwen2.5-72B) trained on train.csv labelled that data, and their 5-fold out-of-fold averages became soft labels for the real rows. Qwen3-14B then trained with a modified TRL `SFTTrainer`: generation loss on the hard label letter plus cross-entropy between option-token logits and the soft label, over all 65 options lettered A to BM. Fold-0 CV 0.955, public 0.950, private 0.946. New to soft targets? Start with [knowledge distillation fundamentals](/blog/machine-learning/edge-ai/knowledge-distillation-fundamentals).

Baiph merged to 37 classes, had DeepSeek write a one-line description of every misconception as lettered options, and showed the question's four choices. A nuance the summaries miss: his table puts the three models trained on the 80k synthetic data in "submission 2" and his non-synthetic members in "submission 1 (best)"; the team writes that extra data plus distillation helped single models "but there is no benefit after fusion". The final fusion was four 37-class and four 65-class models at equal weight, all cast as multiple-choice generation so vLLM could serve them in time.

### 3rd: monsaraida & Masaya, the public leader

**monsaraida** trained a LoRA Qwen3-14B sequence classifier, chosen over ten bases including gemma-2-9b, three maths models, Mixtral-8x7B and a pruned gpt-oss. Showing **all choices plus the selected one** gained over +0.001; a per-question "common mistakes" hint list, +0.0003. A 65-class main head shared training with True/False, Category and 36-class misconception heads. Against noise: **R-Drop** (over +0.001 CV), **AWP** (slight), **EMA** (stability). On the T4, fp16 instead of bf16 was 2x faster and dropping max-length padding another 2x, so **4x**, spent on more ensemble members; a second stage re-inferred the least confident 50%.

**Masaya** used CausalLMs that answer with a letter from **only that question's options** (Correct, Neither, its 2 to 5 misconceptions), True/False added back by rule: +0.002 to +0.003 and about 3x faster. Listing the other answer choices added +0.003 to +0.004. LoRA r=16, alpha 32, all seven projections, 2 epochs, LR 1e-4.

| Model | CV (fold 0) | Public | Private | Inference |
| --- | --- | --- | --- | --- |
| Qwen2.5-14B-AWQ | 0.9469 | 0.943 | 0.942 | 30 min |
| Qwen2.5-32B-AWQ | 0.9498 | 0.949 | 0.944 | 60 min |
| Qwen2.5-72B-GPTQ | n/a | 0.950 | 0.946 | 190 min |
| Qwen2.5-72B-GPTQ with EMA | n/a | 0.950 | **0.948** | 190 min |
| Qwen2.5-32B-AWQ, no choices in prompt | 0.9474 | 0.945 | 0.941 | 60 min |

![3rd place: private score against inference minutes from 14B to 72B](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-10.webp)

The 72B was merged, GPTQ-quantised and CPU-offloaded, and only low top-1-probability rows went to it, cutting its time to about an hour. The EMA 72B was the best private single model and was left out because its public score looked weaker: the public-LB trap the winner avoided.

## 8. Ranks 4 to 10, one by one

For each team: what they built, how it ran, why it fit this data, and what it bought. All seven finished within 0.00034 of each other on private, so "what it bought" is the team's own ablation, not a ranking argument.

### 4th: THLUO, a pointwise reranker that reads examples

**What.** A solo entry built around one strong single model: a **pointwise Yes/No reranker**, borrowed from the Eedi 1st place, that judges one candidate diagnosis at a time.

![4th place: the prompt_v2 ladder](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-11.webp)

**How.** Labels were cut from 65 to 37 by rule, then to the 4 to 6 candidates each question shows in train. Each prompt holds one candidate and asks "Does this diagnosis is correct? (Yes/No)"; all candidates of a row share a batch, with cross-entropy over their Yes logits. The distinguishing idea, **prompt_v2**, puts up to 6 real explanations for *every* candidate into the prompt. Backbone Qwen3-Reranker-8B, distilled from Qwen2.5-Math-72B, served with vLLM; the QuestionId 31778 rows were fixed in train.

**Why it worked.** A student's sentence is easier to judge against real examples of each misconception than against a bare label name, and pointwise scoring never wastes capacity on labels the question cannot take.

**What it bought.** CV 0.9473 to 0.9493 and private 0.943 to 0.946, at the cost of inference rising from 40 minutes to 4 hours. His best single model (full data, 2 epochs) scored 0.949 private, above his final blend (0.94835), because the Qwen3-32B-AWQ partner was weaker on private. Retrieving *similar* explanations instead of random ones, chain of thought, and a listwise ranker all failed. [Reranker models](/blog/machine-learning/large-language-model/reranker-models-training-finetuning-case-studies) covers pointwise versus listwise.

### 5th: Naoism, diversity over a best model

**What.** No member above 14B; the thesis was that the remaining errors sit in rare `True_Misconception` rows and ambiguous explanations, and any one model's quirks bias exactly those.

![5th place: six members, two label schemes, one ensemble above all of them](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-12.webp)

**How.** Six members (Gemma2-9B twice, Qwen2.5-14B twice, Qwen3-8B, DeepSeek-Math-7B) mixed **37- and 65-class heads** on purpose, each with its own prompt; two were **unmodified public notebooks**. CV used StratifiedGroupKFold grouped by explanation text with spaces and periods removed, because identical explanations inflated scores. Once single models reached ~0.947 public, CV and LB stopped correlating, so membership was picked on public LB with near-uniform weights.

**Why it worked.** Averaging probabilities from models that err differently cancels idiosyncratic mistakes on ambiguous rows, which is where the points were.

**What it bought.** Every member scored 0.938 to 0.943 private; the ensemble scored 0.94830. He calls the public-LB selection a gamble that paid.

### 6th: Manan Jhaveri, the "Qwen-semble" and recycled duplicates

**What.** A pure 37-label classification ensemble whose best idea was in the data, not the model.

![6th place: conflicting duplicates dropped, pseudo-labelled, added back](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-13.webp)

**How.** QLoRA (rank 128) sequence classifiers on Qwen3-Embedding-8B, Qwen3-14B and Qwen2.5-14B, max length 160. Conflicting duplicates (same answer and explanation, different labels) were dropped, then **pseudo-labelled by the ensemble and added back**. About 50 rule-based augmentations per category (digits for words, "plus" to "+", typos) and 100 to 120 GPT-4o rows for each of the 10 rarest labels filled the tail.

**Why it worked.** A duplicate with two labels teaches the model nothing but confusion; one consistent label from an ensemble turns it into signal.

**What it bought.** Best single 0.949 public with the pseudo-labelled duplicates. A 0.945 member trained on augmentation looked weak alone, yet removing it always hurt; ~10k augmentations, 65 labels and focal loss did not help.

### 7th: S T I T Y, label-token logits and 50k synthetic rows

**What.** Five members, three pipelines, one formulation: give every label a token and train cross-entropy **directly on those token logits**.

![7th place: label-token logits and the synthetic funnel](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-14.webp)

**How.** Only the question's relevant candidates went into the prompt. For every (True/False, question, misconception) group with 5 or more rows, GPT-4.1 or GPT-5-mini wrote new explanations from 3 real references: ~200,000 generated, ~50,000 used unfiltered. Targets mixed 50% original label with 50% out-of-fold Qwen2.5-32B soft labels, so the synthetic labels were never trusted outright. Members: Gemma-2-9B, Qwen2.5-32B-AWQ, R1-Distill-Qwen-32B and sinchir0's full-FT Qwen3-8B.

**Why it worked.** Label-token logits score like a classifier head but run at vLLM generation speed, which bought ensemble room on the T4s.

**What it bought.** Synthetic data gave +0.002 to +0.005 LB on a Gemma2-9B baseline and mixed results elsewhere; the Gemma plus Qwen-32B pair reached 0.952 public, 0.948 private.

### 8th: Takashi Someya, the hidden options rebuilt

**What.** Fifty CausalLMs whose prompts show something the data hid: the other answer choices.

![8th place: the reconstructed answer options and single-token labels](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-15.webp)

**How.** He recovered each question's a to d options from student explanations and rewrote questions as "Which number is the greatest? (a) 6 (b) 6.2 (c) 6.079 (d) 6.0001". Labels became 65 single-token symbols. LoRA r 16 on Qwen2.5-7B, Qwen2.5-14B-AWQ, Qwen3-8B and Qwen3-14B-AWQ; batch size and learning rate swung CV so much that he grid-searched them. About 30,000 gpt-5 and o3 rows targeted cells with low out-of-fold MAP. Final: 10 settings x 5 folds.

**Why it worked.** A misconception is a wrong choice made for a reason; seeing the distractors lets the model compare what was picked with what was not.

**What it bought.** Each member scored 0.944 to 0.946 private, the ensemble 0.948; synthetic data at most ~0.001. The LB-best ensemble beat the CV-best on private.

### 9th: kanto-kaggler, two 32B families and AWQ

**What.** The simplest strong recipe in the top 10: two 32B CausalLMs, 5 folds each, plain logit average.

![9th place: AWQ at one sixth of the time, and the two-family gain](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-16.webp)

**How.** Built on sinchir0's notebook: 65 added label tokens, QLoRA with the head and label embeddings trainable. Qwen2.5-32B-Instruct (r 32) and R1-Distill-Qwen-32B (r 64), 2 epochs on a Colab A100. Known annotation errors were fixed by row id. Inference ran in vLLM at 460 minutes for 10 models.

**Why it worked.** Two strong families disagree more usefully than two seeds of one; quantisation choice decided whether ten 32B models fit at all.

**What it bought.** Each family's 5 folds scored 0.946 private; both together 0.948. Moving from bitsandbytes to AWQ kept accuracy at about one sixth of the time, and swapping in two 72B models scored *below* ten 32Bs.

### 10th: Liwen Zheng, a classifier head served by vLLM

**What.** Fifteen 65-class classifiers (5 folds x Qwen3-Reranker-8B, Qwen3-Embedding-8B, Qwen2.5-32B), a first medal.

![10th place: backbone in vLLM embed mode, head outside](/imgs/blogs/kaggle-map-student-math-misunderstandings-solutions-17.webp)

**How.** Loss mixed focal loss with label-smoothed cross-entropy, with **per-class weights phased in over the first ~33% of steps**. For serving, the merged 32B backbone was split from its head, GPTQ-quantised to 4 bits, run in vLLM with `task="embed"` and last-token pooling, and the FP16 head applied outside. Members were blended on logits.

**Why it worked.** Classification heads are accurate but usually slow on T4s; embed mode gives them vLLM's batching. The weight warmup stops rare classes from destabilising early training.

**What it bought.** One 8B 0.942 private, 8B x 5 folds 0.946, all fifteen 0.948. Pointwise and listwise rerankers on top did not help.

## 9. Ranks 11 to 20

**Gold and silver with writeups.** **12th, Eisuke Okuda** distilled five Qwen2.5-14B students from two 72B teachers, his biggest gain at +0.003 to +0.005, and used an LLM rubric of explanation quality to **rebuild the CV split**. **13th, iws** (public 3rd) combined two Qwen3-14B-Base classifiers with four listwise Qwen3-32B and Qwen2.5-72B CausalLMs and picked models on **held-out synthetic data**, since on public "nearly any combination yielded similar scores"; he kept gold by 0.00002. **15th, You've Already Won** trained Qwen3-14B and Phi-4 models on 37 classes with `Neither:NA` shared across questions and `Correct:NA` per question; over-tuning weights to public cost them gold, as 15-plus unselected submissions scored 0.948 private or better.

**18th, Chris Deotte: the contrasting entry.**

<figure class="blog-anim">
<svg viewBox="0 0 760 410" role="img" aria-label="Chris Deotte's pyramid ensemble: small models score all test rows, then medium, large and extra-large models re-score the most uncertain 50%, 10% and 6% of rows with weights 2x, 4x and 8x" style="width:100%;height:auto;max-width:860px">
<style>
.mp-t{font:600 17px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.mp-s{font:14px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.mp-l{font:600 14px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.mp-bar{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.mp-tick{stroke:var(--border,#d1d5db);stroke-width:1}
.mp-hi{fill:var(--accent,#6366f1);opacity:.55;transform-box:fill-box;transform-origin:right center;animation:mp-shrink 16s ease-in-out infinite}
.mp-lad{fill:var(--accent,#6366f1);opacity:.75}
.mp-row{fill:var(--accent,#6366f1);opacity:0}
.mp-st{opacity:0}
.mp-static{opacity:0}
@keyframes mp-shrink{0%,22%{transform:scaleX(1)}25%,47%{transform:scaleX(.5)}50%,72%{transform:scaleX(.1)}75%,97%{transform:scaleX(.06)}100%{transform:scaleX(1)}}
@keyframes mp-w1{0%,22%{opacity:1}25%,97%{opacity:0}100%{opacity:1}}
@keyframes mp-w2{0%,22%{opacity:0}25%,47%{opacity:1}50%,100%{opacity:0}}
@keyframes mp-w3{0%,47%{opacity:0}50%,72%{opacity:1}75%,100%{opacity:0}}
@keyframes mp-w4{0%,72%{opacity:0}75%,97%{opacity:1}100%{opacity:0}}
@keyframes mp-r1{0%,22%{opacity:.14}25%,97%{opacity:0}100%{opacity:.14}}
@keyframes mp-r2{0%,22%{opacity:0}25%,47%{opacity:.14}50%,100%{opacity:0}}
@keyframes mp-r3{0%,47%{opacity:0}50%,72%{opacity:.14}75%,100%{opacity:0}}
@keyframes mp-r4{0%,72%{opacity:0}75%,97%{opacity:.14}100%{opacity:0}}
.mp-a1{animation:mp-w1 16s ease-in-out infinite}
.mp-a2{animation:mp-w2 16s ease-in-out infinite}
.mp-a3{animation:mp-w3 16s ease-in-out infinite}
.mp-a4{animation:mp-w4 16s ease-in-out infinite}
.mp-b1{animation:mp-r1 16s ease-in-out infinite}
.mp-b2{animation:mp-r2 16s ease-in-out infinite}
.mp-b3{animation:mp-r3 16s ease-in-out infinite}
.mp-b4{animation:mp-r4 16s ease-in-out infinite}
@media (prefers-reduced-motion:reduce){.mp-hi,.mp-st,.mp-row{animation:none}.mp-hi{transform:none}.mp-st,.mp-row{opacity:0}.mp-static{opacity:1}}
</style>
<text class="mp-t" x="40" y="30">Pyramid ensemble (18th place): bigger models only see the hardest rows</text>
<text class="mp-s" x="40" y="56">all test rows, sorted by current uncertainty (most uncertain on the right)</text>
<rect class="mp-bar" x="40" y="68" width="680" height="46" rx="6"/>
<rect class="mp-hi" x="40" y="68" width="680" height="46" rx="6"/>
<line class="mp-tick" x1="380" y1="64" x2="380" y2="118"/>
<line class="mp-tick" x1="652" y1="64" x2="652" y2="118"/>
<line class="mp-tick" x1="679" y1="64" x2="679" y2="118"/>
<text class="mp-s" x="40" y="134">0%</text>
<text class="mp-s" x="362" y="134">50%</text>
<text class="mp-s" x="612" y="134">10%</text>
<text class="mp-s" x="684" y="134">6%</text>
<text class="mp-l mp-st mp-a1" x="40" y="164">Stage 1: small models score 100% of rows, weight 1x</text>
<text class="mp-l mp-st mp-a2" x="40" y="164">Stage 2: medium models re-score the most uncertain 50%, weight 2x</text>
<text class="mp-l mp-st mp-a3" x="40" y="164">Stage 3: large models re-score the most uncertain 10%, weight 4x</text>
<text class="mp-l mp-st mp-a4" x="40" y="164">Stage 4: an extra-large model re-scores the top 6%, weight 8x</text>
<text class="mp-l mp-static" x="40" y="164">Four stages: 100% (1x), 50% (2x), 10% (4x), 6% (8x) of rows</text>
<rect class="mp-row mp-b1" x="30" y="180" width="700" height="34" rx="6"/>
<rect class="mp-row mp-b2" x="30" y="220" width="700" height="34" rx="6"/>
<rect class="mp-row mp-b3" x="30" y="260" width="700" height="34" rx="6"/>
<rect class="mp-row mp-b4" x="30" y="300" width="700" height="34" rx="6"/>
<text class="mp-l" x="40" y="202">1 small models, 1x</text>
<text class="mp-l" x="40" y="242">2 medium models, 2x</text>
<text class="mp-l" x="40" y="282">3 large models, 4x</text>
<text class="mp-l" x="40" y="322">4 extra-large model, 8x</text>
<rect class="mp-lad" x="260" y="186" width="460" height="22" rx="4"/>
<rect class="mp-lad" x="490" y="226" width="230" height="22" rx="4"/>
<rect class="mp-lad" x="674" y="266" width="46" height="22" rx="4"/>
<rect class="mp-lad" x="692" y="306" width="28" height="22" rx="4"/>
<text class="mp-s" x="40" y="360">uncertainty is recomputed after every stage, so each subset is re-picked</text>
<text class="mp-t" x="40" y="392">CV 0.951, public 0.952, private 0.947</text>
</svg>
<figcaption>Chris Deotte's 18th-place pyramid: each stage re-scores a smaller, harder slice of the test rows with a bigger model and a larger weight.</figcaption>
</figure>

Deotte trained about 1,000 models over three months across sequence classification, single-token CausalLM, shuffled multiple choice and a three-head model, on backbones from 1B to 72B. The submission spends compute where uncertainty is, the opposite of the winner's two validated 32B families: CV 0.951, public 0.952, private 0.947. His synthetic-data verdict: "mostly not" an improvement.

**No writeup.** **sayoulala (11th), AnnieGo & kyoumonemui (14th), Takoi (16th), RAG (17th), Hacker (19th) and Kelvin (20th)** published nothing the leaderboard links or the forum contains. Their methods are unknown and their matrix columns are shaded; Kelvin's +79 and Hacker's +51 rank climbs stay unexplained.

## 10. The other 17 writeups, ranks 22 to 243

**31 writeups found, all covered**: the 14 above, plus 17 more that the leaderboard links. One line each, grouped by approach; scores are the teams' own.

**One model, done well.** [22nd](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/place-22-with-only-1-model) (Martin Kovacevic Buvinic, public 69th) used a single Qwen3-14B QLoRA classifier, 4 folds x 2 seeds, with all answer options and the question's possible misconceptions in the prompt. [243rd](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/0-948-public-and-0-945-private-using-single-mo) (Skill Issue) trained one Qwen2.5-14B on ~70k rows, adding 38k scraped from the Diagnostic Questions site and relabelled where 8 of 12 LLMs agreed: 0.948 public, 0.945 private.

**Classifier ensembles with per-question filtering.** [24th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/public-8th-private-24th-missing-a-gold-solution) (D | I | L | L | X, public 8th) blended a Qwen3-Reranker-8B scoring 65 option tokens through a vLLM logits processor with four 8-bit seq-cls models and a x3 rare-class boost. [30th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/rank-30-solution) (LYZ) rank-blended a 5-fold Qwen2.5-14B classifier with per-question 6-way CausalLMs: 0.951 public, 0.947 private. [31st](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/private-31st-public-5th-solution-multi-head-ar) (Yannan Chen, public 5th) gave one Qwen 32B a global 37-label head plus 15 per-question heads. [45th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/45th-place-silver-medal-a-multi-llm-ensemble-a) (Jatin Mehra_666) averaged six 4B to 8B classifiers with True/False filtering: 0.947 private. [74th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/public-29-private-75-approach-simple-blend-of-mu) (Mathing misconception, public 29th) hill-climbed eight 65-class models. [180th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/map3-competition-lb) (WOOSUNG YOON) trained small models on label subsets: 0.949 public, 0.945 private. [203rd](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/public-32private-214th-place) (Urvish, public 32nd) used five LoRA r8 models with back-translation for rare classes.

**Augmentation and synthetic data.** [26th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/26th-place-solution) (Fosca) swapped in another question's explanation labelled Neither, +0.001 to +0.002 per model across 11 backbones. [55th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/21-public56-private-solution-data-augmentation) (Goose, public 21st) rebuilt option letters and added typo and number-form noise, +0.001 to +0.002 CV. [98th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/100th-place-bronze-solution-43rd-on-public-lb) (Seki & Tada) added Gemini 2.5 Pro explanations for hard minority labels to a public disagreement ensemble.

**Generation targets and adapter merging.** [63rd](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/upshake-319-places-gemini-fewshot-labels) (Jerry, public 366th) found few-shot Gemini 2.5 Pro alone reached 0.9077 MAP@3 and used its top 3 as targets for a Qwen3-4B decoder, about +0.0005 CV. [229th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/private-lb-0-945-merging-lora-adapters) (Bilzard) merged fold LoRAs by concatenation: +0.0030 against +0.0044 for a seed ensemble, at 1/N the inference cost, the opposite of 9th's failed merge.

**Public notebooks plus post-processing.** [110th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/private-lb-0-946-public-notebook-postprocessin) (¯\\\_(ツ)\_/¯) zeroed any misconception never seen with that question and answer: 0.946 private. [111th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/0-001-gain) (Overfit O'Clock) swapped vote scoring for weighted logit averaging in a public 4-model ensemble: 0.945 to 0.946 private.

**Not a solution.** [105th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/mic-drop) (Prashant Kikani) links a short post on the winner's single last-day submission.

## 11. What the forum taught everyone

- **"Does Test Data Have Questions Different Than Train Data?"** (Deotte, discussion 589400): same 15 questions, True/False derivable, the QuestionId 31778 errors. This thread made 37-class models and per-question masks standard.
- **"Is Public LB 0.950 a Resistance Level?"** (discussion 591054): the noise ceiling, named early.
- **Public notebooks became ensemble members.** Deotte's Gemma2-9B classifier, jaytonde's DeepSeek-Math-7B and sinchir0's full-FT Qwen3-8B notebook seeded at least 5th, 7th, 9th and 10th.
- **"The Rise of the 1-Shot Submit"** (hengck23, discussion 611998): the post-mortem on the winner's single submission.
- **"Why Are Gold Medal Teams Skipping Qwen3 for Qwen2.5?"** (discussion 612201): never settled.

## 12. What did not work

From the 14 writeups; "failed" means no leaderboard gain for that team, not a law.

| Idea | Reported failing | Note |
| --- | --- | --- |
| Chain of thought before the label | 4th (biggest time sink), 13th | |
| Listwise reranker | 4th, 10th | worked for 13th |
| Pointwise or pairwise rerank on a classifier | 9th, 10th; pairwise too slow for 3rd | |
| Retrieved similar explanations in the prompt | 4th | random per-label examples did work |
| 70B to 72B under the time limit | 9th, 13th | 3rd's EMA 72B was its best private single |
| Llama-3.3-70B, Gemma, Mistral, gpt-oss-20b | 3rd, 9th; gemma-2-9b unstable for 15th | Gemma2-9B worked for 5th, 7th |
| LLM synthetic training data | 12th, 13th, 18th | worked for 2nd, 7th |
| ~10k rule-based augmentations | 6th | ~50 per category helped |
| Two-stage or hierarchical Category then Misconception | 6th, 10th | |
| Focal, bootstrapping or smoothing losses | 6th; inconsistent for 15th | worked for 10th |
| Correct-vs-Neither swap post-processor | 15th | |
| Merging fold LoRAs; distilling into ~1B encoders | 9th; 12th | |
| Flipping True/False on QuestionId 31778 at inference | 3rd | 4th, 9th, 10th fixed train rows instead |

## 13. Lessons that transfer

1. **When labels are noisy, build the yardstick before the model.** The winner judged changes on a hardest-fold, 3-seed ensemble and on loss; 13th used a synthetic holdout. Both say public LB would have misled them. (1st, 13th.)
2. **Shrink the output space to what this input can be.** Rule-derived True/False and scoring only the question's candidates was faster and more accurate for 1st, 3rd and 4th. (1st, 3rd, 4th.)
3. **Score many candidates against one shared prefix.** A suffix mask or prefix caching encodes context once. (1st.)
4. **Old GPUs reward systems work.** INT8 kernels at 40+ TFLOPS versus ~20, layer streaming, fp16 not bf16, no padding turned 14B budgets into 32B budgets. (1st, 3rd.)
5. **Spend big-model compute only on rows that need it.** Masaya's 72B on low-confidence rows and Deotte's pyramid. (3rd, 18th.)
6. **Soft labels beat louder hard labels.** Teacher soft targets handled noise for 2nd, 4th, 7th and 12th. (2nd, 4th, 7th, 12th.)

### If you enter a competition like this

- Read the data thread first: what overlaps between train and test, and what does it make free?
- Measure seed variance on day one; if it exceeds the gains you hope for, validate on multi-seed ensembles.
- Trust validation loss over a noisy ranking metric.
- Restrict outputs per input, in the architecture if you can.
- Profile the inference GPU early: dtypes, real TFLOPS, disk (`/kaggle/working`, not `/tmp`).
- Use synthetic data for rare classes with soft labels, and expect it to help single models more than ensembles.
- Pick final submissions from your offline yardstick.

## 14. References

**Competition**

- [MAP - Charting Student Math Misunderstandings competition page](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings) (scores from Kaggle's leaderboard API)

**Writeups by rank**

- 1st, tascj: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/1st-place-solution)
- 2nd, looking for remote job: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/map2025-private-and-public-2nd)
- 3rd, monsaraida & Masaya: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/3rd-place-solution)
- 4th, THLUO: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/4th-place-solution-single-model-pb-0-948-lb-0-951)
- 5th, Naoism: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/5th-place-solution)
- 6th, Manan Jhaveri: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/mananjhaveri-map-6th-place-solution)
- 7th, S T I T Y: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/private-7th-public-10th-place-solution)
- 8th, Takashi Someya: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/8th-place-solution)
- 9th, kanto-kaggler: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/9th-place-solution), [Zenn article](https://zenn.dev/mkj/articles/1f374627377474)
- 10th, Liwen Zheng: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/10th-place-solution)
- 12th, Eisuke Okuda: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/12th-place-solution)
- 13th, iws: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/map-competition-13th-place-gold-medal-solution)
- 15th, You've Already Won: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/15th-place-solution-writeup)
- 18th, Chris Deotte: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/18th-place-pyramid-ensemble)
- 22nd, Martin Kovacevic Buvinic: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/place-22-with-only-1-model)
- 24th, D | I | L | L | X: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/public-8th-private-24th-missing-a-gold-solution)
- 26th, Fosca: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/26th-place-solution)
- 30th, LYZ: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/rank-30-solution)
- 31st, Yannan Chen: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/private-31st-public-5th-solution-multi-head-ar)
- 45th, Jatin Mehra_666: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/45th-place-silver-medal-a-multi-llm-ensemble-a)
- 55th, Goose: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/21-public56-private-solution-data-augmentation)
- 63rd, Jerry: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/upshake-319-places-gemini-fewshot-labels)
- 74th, Mathing misconception: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/public-29-private-75-approach-simple-blend-of-mu)
- 98th, Seki & Tada: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/100th-place-bronze-solution-43rd-on-public-lb)
- 105th, Prashant Kikani: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/mic-drop)
- 110th, ¯\\\_(ツ)\_/¯: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/private-lb-0-946-public-notebook-postprocessin)
- 111th, Overfit O'Clock: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/0-001-gain)
- 180th, WOOSUNG YOON: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/map3-competition-lb)
- 203rd, Urvish: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/public-32private-214th-place)
- 229th, Bilzard: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/private-lb-0-945-merging-lora-adapters)
- 243rd, Skill Issue: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/0-948-public-and-0-945-private-using-single-mo)
- Forum threads: [discussion index](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/discussion), [589400](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/discussion/589400), [591054](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/discussion/591054), [611998](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/discussion/611998), [612201](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/discussion/612201)

**Code**

- 1st, tascj: [submission notebook](https://www.kaggle.com/code/tascj0/map-submit), [GitHub repo](https://github.com/tascj/kaggle-map-charting-student-math-misunderstandings), [offload_adam](https://github.com/tascj/offload_adam)
- 6th, Manan Jhaveri: [GitHub repo](https://github.com/mananjhaveri/MAP-Charting-Student-Math-Misunderstandings-6th-place-solution)
- 7th, S T I T Y: [synthetic dataset](https://www.kaggle.com/datasets/isakatsuyoshi/map-synthetic-dataset)
- 15th, You've Already Won: [GitHub repo](https://github.com/T3pp31/map-charting-student-math-misunderstandings)
