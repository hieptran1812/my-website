---
title: "Google Tunix Hack: how 15 winners taught a 2B Gemma to show its work"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "A judged Kaggle hackathon asked 319 teams to post-train Gemma 2 2B or Gemma 3 1B to reason in tags inside one 9-hour TPU session. All 15 prize winners in depth, the other 298 published writeups by recipe, the reward designs and data, and what the rubric actually rewarded."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "hackathon", "grpo", "reinforcement-learning", "reward-design", "gemma", "tunix", "tpu", "distillation"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 48
---

> **TL;DR.** The Google Tunix Hack (Kaggle, 11 November 2025 to 12 January 2026, 319 teams, 100,000 USD) asked for a Gemma 2 2B or Gemma 3 1B that writes `<reasoning>…</reasoning><answer>…</answer>`, post-trained with Google's JAX library Tunix inside **one 9-hour Kaggle TPU session**. Judges scored the notebook (35), the model on held-out prompts with an LLM judge plus humans (45), and a 3-minute video (20). Six entries were placed; nine got unranked Honorable Mentions. **The decisive lever was reward design for answers nobody can check:** five of the six placed entries found a dense, cheap signal for creative writing and summaries. **The one lesson:** once SFT has taught the format, the format reward goes flat, and whatever you reward next *is* your model.

![The brief on one card: a Kaggle TPU v5e-8 for 9 hours, a Gemma 2 2B or Gemma 3 1B, a tagged output under 1K tokens, four deliverables, 319 teams and a 100,000 USD pool split across six places plus nine Honorable Mentions](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-1.webp)

The card above is the whole contest. There is no leaderboard: a panel read the notebooks, sampled the models and watched the videos. A slightly better model that could not prove it, or could not run in one session, lost to one that did both.

Every number below is **the team's own claim** unless marked as the host's. Judges never published per-team scores or the held-out prompts. The six placed entries are ranked; the nine Honorable Mentions (HMs) are listed in host order, which is not a rank.

The [Nemotron Reasoning Challenge](/blog/machine-learning/learn-from-kaggle/kaggle-nvidia-nemotron-reasoning-challenge-solutions) is its scored cousin; [AIMO Progress Prize 2](/blog/machine-learning/learn-from-kaggle/aimo-progress-prize-2-published-solutions) is the opposite extreme.

## 1. The brief in 60 seconds

| Item | Value |
| --- | --- |
| Library | Tunix, Google's JAX-native post-training library; starter = Tunix GRPO demo on Gemma2-2B |
| Model | Gemma 2 2B or Gemma 3 1B in practice |
| Output | `<reasoning>trace</reasoning><answer>…</answer>`, under 1K tokens, English, no tools, no images |
| Hardware | Kaggle TPU v5e-8, 9 h per session, 20 h per week |
| Deliverables | Writeup of at most 1,500 words, public notebook, video of at most 3 minutes, cover image |
| Field | 319 teams, 444 competitors |
| Prizes | 1st 30,000, 2nd 25,000, 3rd 15,000, 4th to 6th 10,000 each (USD), plus 9 HMs |

The output format is the brief's real content, and the redrawn sample below shows why it is harder than it looks.

![Two illustrative toy prompts: a pen-price word problem whose tagged answer can be checked against a reference by format and answer rewards, and a two-line rain poem that has no reference at all, so only a dense reward can score its reasoning](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-22.webp)

The math item is easy to reward: check the tags, parse `8`, compare. The poem has tags too, but nothing to compare against, and the held-out set explicitly included creative writing, ideation and summarisation. Every serious entry had to answer one question: **what reward fires on the poem?**

## 2. The judging rubric, with its weights

![The rubric drawn to scale as one 100-point bar: notebook quality 35, model quality 45 on held-out verifiable and non-verifiable prompts, video 20, and a dashed optional 15 beyond the bar for a multi-session model](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-2.webp)

| Criterion | Points | What it covers |
| --- | --- | --- |
| Notebook quality | 35 | Training data, hyperparameters, prompt, strategy |
| Model quality, single session | 45 | The checkpoint the notebook produces in **one** 9 h TPU session, judged by "a combination of LLM-as-a-judge and human judgment" on held-out creative writing, ideation, summarization, math, coding and basic science |
| Video quality | 20 | 3 minutes or less |
| Optional bonus | +15 | A multi-session or private-data model, submitted as a Kaggle Model that loads in Tunix's Gemma code |

Two consequences shaped every winning recipe.

**55 of the base 100 points are about explanation.** Notebook plus video outweigh model quality, which is why the host's reasons read like paper reviews. Between another hour of GRPO and an ablation table, the rubric says take the table.

**Model quality is measured on the single-session checkpoint.** A hackathon about RL was, underneath, a scheduling problem: fit SFT, maybe a preference stage, GRPO, maybe a judge, and export into 540 minutes. The host published reasons, not scores, so I infer none.

## 3. What made it hard

**The judged set was mostly unverifiable.** Only math, coding and arguably basic science have a reference to match. GRPO, the starter's algorithm, needs a scalar reward per sampled answer. For a summary there is none.

**Format rewards saturate.** After a short SFT warm-up the model emits perfect tags nearly every time; Gemma3Think measured 99%. From then on, a format reward gives every sampled answer the same score. GRPO computes advantages *relative to the group*:

$$A_i = \frac{r_i - \mathrm{mean}(r_1, \dots, r_G)}{\mathrm{std}(r_1, \dots, r_G)}$$

where $r_i$ is the reward of the $i$-th of $G$ sampled answers to one prompt. Identical rewards mean zero advantage and zero gradient. The 4-Tier team saw the model learn the format "within tens of samples" while loss sat near 1.0: it was wrapping its base answers in tags and learning nothing else. The [GRPO walkthrough](/blog/machine-learning/large-language-model/fine-tuning-llm-with-grpo) covers the full objective; the toy below shows the failure and the fix.

```python
# Illustrative toy, not any team's code: why a saturated format reward
# gives GRPO nothing to learn from, and why a dense judge score does.
import math

def grpo_advantages(rewards, eps=1e-6):
    """Group-relative advantage: (r - mean) / std within one prompt's group."""
    n = len(rewards)
    mean = sum(rewards) / n
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / n)
    return [round((r - mean) / (std + eps), 2) for r in rewards]

def expected_rating(probs):
    """G-Eval style: expectation over rating tokens 1..5, mapped to [0, 1]."""
    e = sum(p * k for k, p in enumerate(probs, start=1))
    return round((e - 1) / 4, 3)

# Four rollouts for one creative-writing prompt, all perfectly formatted
# after SFT. There is no reference answer, so correctness cannot fire.
format_reward = [1.0, 1.0, 1.0, 1.0]
print("format only     :", grpo_advantages(format_reward))

# Same four rollouts, now also scored by a judge's rating distribution.
judge_probs = [
    [0.05, 0.10, 0.20, 0.40, 0.25],
    [0.00, 0.05, 0.15, 0.45, 0.35],
    [0.10, 0.30, 0.40, 0.15, 0.05],
    [0.00, 0.00, 0.10, 0.50, 0.40],
]
dense = [expected_rating(p) for p in judge_probs]
print("judge scores    :", dense)
total = [f + d for f, d in zip(format_reward, dense)]
print("format + judge  :", grpo_advantages(total))
# Argmax rating would give rollouts 1, 2 and 4 the same score of 4.
print("argmax ratings  :", [p.index(max(p)) + 1 for p in judge_probs])
```

```console
format only     : [0.0, 0.0, 0.0, 0.0]
judge scores    : [0.675, 0.775, 0.438, 0.825]
format + judge  : [-0.02, 0.65, -1.61, 0.99]
argmax ratings  : [4, 4, 3, 4]
```

Format alone: four zeros. Add a dense score and the group spreads from −1.61 to 0.99. Note the last line too: a judge that returned only its top rating would tie three of the four rollouts at 4. Hold that thought for 1st place.

**The compute had to hold everything at once.** Policy, reference, KV cache and any judge share one v5e-8. Yuchen20 wrote that an in-process judge "would not fit"; 1st place proved otherwise.

## 4. The winners table: all 15

| Place | Team | Project | Base | Recipe in one line | Source |
| --- | --- | --- | --- | --- | --- |
| 1st | Dubai Chewy Cookie | G-RaR | Gemma 2 2B IT | LoRA SFT, then GRPO with a rubric reward from an on-TPU Gemma-3-12B judge | [writeup](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1768107128907) |
| 2nd | Distilled Santa (David Babu) | Pinocchio-1B | Gemma 3 1B | SFT on gpt-oss-120B traces, SimPO, GRPO with an async Gemini judge | [writeup](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1767940008062) |
| 3rd | Kevin Power | IDEA-E | Gemma 2 2B IT | GRPO with a TF-IDF-to-teacher reward and a 4-phase curriculum | [writeup](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/idea-e-distillation-with-curriculum-guided-grpo) |
| 4th | SandSpec | Tunix Hackathon | Gemma 2 2B IT | SFT, failure-mined DPO, two GRPO stages in 2 h 17 min | [9-word writeup](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1768112993955); [host notebook copy](https://www.kaggle.com/code/windmaple/mattys737-sandeeplleb-submission) |
| 5th | Shanai Nair | On-Policy Distillation | Gemma 3 1B | Offline 4B teacher; student SFT then OPD | [writeup](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/eliciting-reasoning-via-on-policy-distillation) |
| 6th | TheItCrow | Gemma2-Deep | Gemma 2 2B IT | GRPO only, 17 reward functions and a trained reasoning RM | [writeup](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/theitcrow-gemma2-deep-1767955818518) |
| HM | One_Horizon | Gemmatron-Tunix | Gemma 2 2B IT | SFT, GRPO, then self-distill best-of-N back into SFT | [writeup](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/gemmatron-tunix) |
| HM | Yuchen20 | SFT First, DPO Second | Gemma 2 2B IT | No RL: 8K-token SFT, then DPO | [writeup](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1763082571151) |
| HM | TraceCraft | Precision Alignment | Gemma 3 1B IT | GRPO only, patched to 2-GRPO plus Dr. GRPO, no KL | [writeup](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1763040229455) |
| HM | Green | Optimized Tunix | Gemma 2 2B IT | No RL: forked Tunix for full fine-tune at 4K context, then SimPO | [writeup](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/optimized-tunix) |
| HM | OINK BOINK | Project Glassbox | Gemma 2 2B base | SFT, GRPO, best-of-N self-distillation | [writeup](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1764443807640) |
| HM | Keegan Carey | Gemma3Think | Gemma 3 1B IT | Short Qwen3-14B traces, GRPO with a category-routed embedding reward | [writeup](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/gemma3think) |
| HM | chenchienyi et al. | Rubric-Guided Writing | Gemma 3 1B | SFT, GRPO with tiered writing rubrics and a discounted math reward | [writeup](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1766911313944) |
| HM | heissanjay | 4-Tier Hybrid Process Rewards | Gemma 2 2B IT | GRPO only, Gemini judge over five reasoning rubrics | [writeup](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1766324142382) |
| HM | DoD | DOD Google Tunix Hack | Gemma 2 2B IT | Two-stage SFT, GRPO with a likelihood reward for open tasks | [writeup](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/dod-google-tunix-hack) |

The HMs share one host line: "creativity and technical expertise". The placed entries each got a specific reason, quoted in their sections below.

## 5. The landscape: a feature matrix across all 15

![Fifteen winners as columns, placed entries left and Honorable Mentions right, thirteen recipe features as rows with filled, empty, unknown and not-applicable cells and a count per row: Gemma 2 2B in 10 of 15, SFT warm-start in 11, GRPO-family RL in 13, teacher traces in 13 of 14 known](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-4.webp)

I recounted every row from the cells. Gemma 2 2B won 10 of 15 slots. An SFT warm-start appears in 11 of 15; 3rd, 6th, TraceCraft and 4-Tier went straight to GRPO. GRPO-family RL appears in 13 of 15; Yuchen20 and Green used none. Traces from a larger teacher appear in 13 of the 14 entries where it is known. Among the 13 RL entries, 5 put an LLM judge in the reward and 6 found a dense reward with no judge at all. Only 4 of 15 report numbers against a baseline: 2nd, 3rd, 5th and the Rubric HM.

### Table stakes

A Gemma 2 2B IT or Gemma 3 1B policy with LoRA. Traces distilled from a far bigger model (gpt-oss-120B, DeepSeek-Reasoner, Gemini 2.5 Flash, Qwen3-14B, GLM 4.7) and re-tagged into the XML. A format reward plus a verifiable math reward, usually on GSM8K.

### What separated the six placed entries from the HMs

1. **A dense, cheap reward for unverifiable tasks.** On-TPU judge (1st), async API judge (2nd), TF-IDF to a teacher (3rd), token-level teacher supervision (5th), a learned process reward (6th). Only 4th is the exception, and it was cited for model quality. **My read:** this is the strongest separator, because 45 of the 100 points were judged on held-out prompts that included creative writing, ideation and summaries, where a format-plus-math reward says nothing. The ranking within the group is not about density alone: 1st's judge and 5th's teacher reward quality against a criterion, 3rd's TF-IDF rewards resemblance, 6th's reward model barely moved.
2. **Multi-stage pipelines.** 2nd and 4th both run SFT, a preference stage, then GRPO; 5th runs five stages across teacher and student. **My read:** stages are a symptom, not a cause: each exists to fix one failure the previous stage leaves (format, then verbosity, then content), and 1st place won with two stages because its reward did the work of the middle one.
3. **Evidence.** Three of the four baseline-reporting entries are placed. Six of nine HMs report no numbers or only training monitors. **My read:** with 35 points on the notebook, evidence is scored directly; 1st place is the exception that shows a strong design can substitute for it, not that it is optional.
4. **Single-session engineering.** Split meshes, per-algorithm mesh choice, checkpoint chaining. Several HMs carry a single-session caveat instead. **My read:** the judges re-ran one session, so a pipeline that might not finish (Green, Gemmatron) risks being judged on its fallback checkpoint; this is the cheapest of the four to get right and the most competition-specific.

### Where the record contradicts itself

- **Is GRPO worth it on a 1B to 2B model in 9 hours?** Yuchen20: no, their GSPO runs reward-hacked and SFT teaches format more sample-efficiently. Green: GRPO is "repeatedly shown to not converge for small models". Thirteen winners, all six placed, used it anyway.
- **Can an LLM judge fit?** Yuchen20 says no; 1st place fit a 12B one. 4-Tier measured under 2% variance from an API judge at temperature 0; Gemma3Think calls LLM judges "very unreliable".
- **Keep the KL penalty?** TraceCraft dropped KL and the reference, saying KL "often hurt when mis-scaled"; 1st, 4th, 6th, Gemmatron and Gemma3Think kept one, with β from 0.04 to 0.2.
- **How many rollouts per prompt?** 1st, 3rd and TraceCraft used 2; 4th used 4, Gemmatron 6, Pinocchio 8. Nobody ran a matched comparison. G=2 is safe only with a reward that rarely ties (the 1st-place toy above), which is exactly what those three built.
- **Is SFT before RL mandatory?** 1st place argues yes; 3rd placed with no SFT stage per its writeup (the Developers Blog recap says otherwise; I follow the writeup).

## 6. 1st place, G-RaR: the judge moved onto the TPU

Dubai Chewy Cookie (HojunLee, R-Jelly, iph1xs, Kim_daeminmin, Jaeyeon Bang; the writeup also credits Minwoo Kang) won 30,000 USD with the plainest pipeline among the placed entries: one SFT stage, then one GRPO stage. The host gave four reasons: "clever training setup (training model and judge model both on the same TPU), innovative reward design, well-written write-up and strong model performance". Everything below comes from the [writeup](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1768107128907) and the team's [notebook](https://www.kaggle.com/code/hojuna/g-rar-from-sft-to-grpo-for-structured-reasoning). Where both are silent, I say so.

![Eight v5e chips split in two: chips 0 to 3 hold the Gemma-2-2B-IT policy and its reference on a (1,4) mesh, chips 4 to 7 hold a Gemma-3-12B judge on its own (1,4) mesh, rollouts flow right and a G-RaR score in [0,1] flows back, with rubrics pre-generated offline by Gemma-3-27B](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-5.webp)

### The pipeline, end to end

1. **Offline, before the session.** Gemma-3-27B-IT reads every RL question and writes a **three-tier rubric** for it. Each row also gets one of seven task types, and each type has exactly one metric: Creative writing is scored on CraftQuality, Creative ideation on Diversity, Summarization on Coherence, Math on ReasoningCorrectness, Coding on FunctionalCorrectness, Basic science on ScientificCorrectness, Other on GeneralReasoning. Rubrics and types ship inside the dataset, so the judge never generates a rubric at train time.
2. **SFT, a small slice of the session.** QLoRA on Gemma-2-2B-IT: base weights quantised to NF4, LoRA rank 16 and alpha 32, one epoch over the 33,142-row SFT split, LR 2e-5 with 5% warmup and cosine decay to a tenth, micro batch 2 with 4 accumulation steps, sequences up to 4,096 tokens, on a (2,4) FSDP by tensor-parallel mesh over all eight chips. The notebook says SFT "consumed a small fraction of compute (1 epoch) to learn output format".
3. **Re-mesh and load the judge.** Devices 0 to 3 become a (1,4) mesh for the LoRA policy and its frozen reference; devices 4 to 7 become a second (1,4) mesh holding Gemma-3-12B-IT in bfloat16. The SFT LoRA weights are restored and resharded from eight chips onto four.
4. **GRPO, most of the session.** Two generations per prompt (`NUM_GENERATIONS = 2`, citing the 2-GRPO paper), KL weight β 0.08 to the reference, clip ε 0.1, LR 1e-5 with 10% warmup, gradient-norm clip 0.1, temperature 0.9 with top-k 50. Prompts are capped at 1,024 tokens and filtered so they fit under **both** the policy's and the judge's tokenizer; generations are capped at 1,024 tokens. The default config is 1,000 steps at micro batch 4.
5. **Evaluation.** Four tracked axes: format accuracy, exact match, mean G-RaR, and a "G-RaR threshold pass rate", the share of answers whose reward reaches 0.8 (an expected rating of 4.2 or better).

**Compute budget.** The team gives the split in words, not hours: SFT small, GRPO "the majority of TPU time". The writeup reports no wall-clock time per stage, and the public notebook carries no cell outputs, so the steps actually run, the stage times and the final evaluation numbers are not in the record.

### The key trick, part 1: a judge that fits

"A 12B judge won't fit next to the policy" sounds like a hardware fact. It is a layout fact. My arithmetic, not the team's: a v5e chip has 16 GB of HBM. A 12B judge in bfloat16 is about 24 GB of weights, about 6 GB per chip across four. The 2.6B policy plus its frozen reference is about 10.4 GB in bfloat16, about 2.6 GB per chip across the other four, leaving room for LoRA state, optimizer and KV cache. Put both on one eight-chip mesh and every step pays to reshard between two very different models; give each its own four chips and neither ever moves.

The second half of the trick is that **the judge never decodes**. The G-RaR prompt ends with "Output ONLY a single digit from 1 to 5", followed by the metric name and a colon, and the code reads the logits at the last position. Scoring a rollout is one prefill of the judge, not a generation loop, which is why a 12B judge is affordable at all. Three engineering details make it robust: digit-token variants ("4", " 4", a newline then "4") are merged by log-sum-exp before the softmax; judge prompts are left-padded into buckets of 256, 512, 1,024, 2,048 or 4,096 tokens so JAX compiles a handful of shapes instead of one per length; and the causal masks per bucket are cached.

### The key trick, part 2: a score that never ties

The judge's five digit logits become a probability distribution, and the reward is its expectation:

$$r_{\text{G-RaR}} = \frac{\sum_{k=1}^{5} k \cdot p(k) - 1}{4}, \quad p(k) = \operatorname{softmax}(\ell)_k$$

where $\ell$ are the judge's logits on the five rating tokens. The notebook implements exactly this map, `(grar_score - 1.0) / 4.0`, so a flat "1" scores 0 and a certain "5" scores 1. The total reward is a weighted sum, format 0.2, exact answer 0.2, G-RaR 0.6, divided by the weight sum.

![Two stacked bars: a GSM8K rollout scores format 0.20 plus answer 0.20 plus G-RaR 0.48 for 0.88 under a ceiling of 1.0; a WritingPrompts rollout scores format 0.20, answer 0, G-RaR 0.44 for 0.64 under a ceiling of 0.8](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-23.webp)

A creative prompt can never earn the exact-answer 0.2, so its ceiling is 0.8. That looks like a bias against writing, but it is not: every rollout in a GRPO group answers the same prompt, so the missing 0.2 is a constant inside the group and cancels in the advantage. What matters is how the group's rewards differ. With two rollouts per prompt, that is all that matters, as this toy shows.

```python
# Illustrative toy, not the team's code: G-RaR's total reward with the
# notebook's weights (format 0.2, exact answer 0.2, G-RaR 0.6), and what a
# group of two rollouts (NUM_GENERATIONS = 2) can learn from it.
import math, random

W_FMT, W_ANS, W_GRAR = 0.2, 0.2, 0.6

def grar(digit_logits):
    # softmax over the judge's logits for "1".."5", expectation, then (E-1)/4
    m = max(digit_logits)
    p = [math.exp(l - m) for l in digit_logits]
    s = sum(p)
    p = [x / s for x in p]
    expected = sum((k + 1) * pk for k, pk in enumerate(p))
    return (expected - 1) / 4, p.index(max(p)) + 1

def total(fmt, ans, g):
    return (W_FMT * fmt + W_ANS * ans + W_GRAR * g) / (W_FMT + W_ANS + W_GRAR)

def adv_pair(r1, r2, eps=1e-6):
    mean = (r1 + r2) / 2
    std = math.sqrt(((r1 - mean) ** 2 + (r2 - mean) ** 2) / 2)
    return (r1 - mean) / (std + eps), (r2 - mean) / (std + eps)

# One creative-writing prompt: no reference answer, so ans = 0 for both.
a, a_top = grar([0.1, 0.4, 1.6, 2.9, 2.2])   # "a 4, leaning 5"
b, b_top = grar([0.3, 1.2, 2.4, 2.6, 0.9])   # "a 4, leaning 3"
ra, rb = total(1, 0, a), total(1, 0, b)
print(f"rollout A: argmax={a_top}  G-RaR={a:.3f}  total={ra:.3f}")
print(f"rollout B: argmax={b_top}  G-RaR={b:.3f}  total={rb:.3f}")
print("advantages, expected score: (%+.2f, %+.2f)" % adv_pair(ra, rb))
ta, tb = total(1, 0, (a_top - 1) / 4), total(1, 0, (b_top - 1) / 4)
print("advantages, argmax score:   (%+.2f, %+.2f)" % adv_pair(ta, tb))

# How often does a pair of rollouts tie (zero gradient) over many prompts?
random.seed(0)
N = 10_000
tie_fmt = tie_arg = tie_exp = 0
for _ in range(N):
    l1 = [random.gauss(0, 1.5) for _ in range(5)]
    l2 = [random.gauss(0, 1.5) for _ in range(5)]
    g1, t1 = grar(l1)
    g2, t2 = grar(l2)
    tie_fmt += 1                       # format-only reward: both formatted after SFT
    tie_arg += (t1 == t2)
    tie_exp += abs(g1 - g2) < 1e-3
print(f"tied pairs out of {N}: format only {tie_fmt}, argmax judge {tie_arg}, "
      f"expected judge {tie_exp}")
```

```console
rollout A: argmax=4  G-RaR=0.734  total=0.640
rollout B: argmax=4  G-RaR=0.598  total=0.559
advantages, expected score: (+1.00, -1.00)
advantages, argmax score:   (+0.00, +0.00)
tied pairs out of 10000: format only 10000, argmax judge 2001, expected judge 32
```

Two things fall out. First, with a group of two the normalised advantage is **+1 and −1 whenever the rewards differ at all**: the size of the judge's preference is thrown away, only its direction survives. Second, the expensive failure is a tie, which gives zero gradient for both rollouts. A format reward ties every pair once SFT has taught the tags; an argmax judge ties about one pair in five in this toy; the expectation ties about one in three hundred. G=2 halves the rollout and judge cost per prompt, and the expectation is what makes G=2 safe.

![Tied pairs out of 10,000 random prompt pairs in the toy: format reward only 10,000, argmax judge rating 2,001, expected judge score 32; with two rollouts any reward difference gives advantages of plus and minus one](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-24.webp)

The section 3 picture, repeated with the team's own normalisation: two responses that both peak at "4" stop tying the moment the reward reads the whole distribution.

![Two toy responses whose judge distributions both peak at rating 4: response A has expected rating 3.70 and response B 4.10, so the argmax reward ties them at 4 while the expected reward separates them, 0.675 against 0.775](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-6.webp)

### Data, and how much of it GRPO saw

69,392 samples, published as HF `comoZ/reasoning-dataset` and mirrored on Kaggle as TFDS. The SFT split, 33,142, keeps only rows with explicit thought processes: 12k math and science rows from OpenThoughts-114k, about 10k creative and 11k general rows from the `chimbiwide` sets (the same author as the Gemma3Think HM). The RL split, 36,250, mixes verifiable GSM8K, Code Contests and SciQ with non-verifiable WritingPrompts, XSum and Dolly. Two checks of my own: the SFT parts sum to 33k, consistent with 33,142; the listed RL parts (4k, 4k, 4k, 10k, 10k, 4.7k) sum to 36.7k, about 450 more than the stated 36,250, so at least one rounded count is off. Either way, about two-thirds of the RL prompts have no reference answer, which is why G-RaR carries 0.6 of the weight.

![G-RaR's 69,392 samples: an SFT bar of 33,142 rows (OpenThoughts, chimbiwide creative, chimbiwide general) and an RL bar of 36,250 rows split into verifiable GSM8K, Code Contests and SciQ and non-verifiable WritingPrompts, XSum and Dolly, with a highlighted slice of about 4,000 prompts the default GRPO config reaches](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-25.webp)

At the notebook's default config, 1,000 steps at micro batch 4 reach about 4,000 prompts, roughly 11% of the RL split, and 8,000 rollouts, each costing one judge prefill. That is an inference from the config, not a reported run; the judged session may have used other values.

### Why it beat 2nd place

Pinocchio-1B also put a judge in the reward: Gemini 2.0 Flash over an async API at about 1,000 evaluations a minute. Per-team scores were never published, so this is a reading of the host's reasons, not of a scorecard. Three differences stand out. **Reproducibility inside the judged run:** G-RaR's judge is open weights on the same TPU, so the judges' re-run needs no API key, no rate limit and no network non-determinism. **Signal shape:** G-RaR reads a probability distribution, while Pinocchio's judge returns scores parsed from text (correctness 0 to 1, reasoning quality 0 to 10), which tie more easily, although Pinocchio's 8 generations per group dilute that. **The rules:** the host's reason names the same-TPU setup first, and it is the one design that turns the single-session constraint into an advantage. In fairness to 2nd place, Pinocchio reported far more evidence (57% to about 72% on 1,000 held-out samples) than G-RaR, which reported none.

### What they reported, and what they did not

- **Ablations:** none. No baseline row, no run without G-RaR, no argmax-versus-expectation comparison, no G sweep.
- **Results:** a training chart only. Total reward rises steadily; mean completion length grows, then stabilises, which the team reads as "reason efficiently rather than verbosely". No held-out number appears in the writeup.
- **What failed:** nothing is reported. The case that SFT is "mandatory" (without the tags, format rewards stay near zero and answers cannot be extracted; unstructured outputs make gradients noisy; a cold start must learn structure and reasoning at once and risks collapse) is an argument, not a measured ablation.
- **One claim the code does not show.** The writeup says the split mesh gives "true parallelism" between rollouts and scoring. In the notebook, the reward function builds the judge batch after the rollouts exist and calls `block_until_ready()` on the judge's logits. What the split certainly buys is memory and zero resharding; whether rollout and scoring overlap is asserted, not measured.

**Assessment.** With no ablation, nobody can say how much of the model quality came from G-RaR rather than from SFT on good traces, and that gap is real. My judgement is that the reward design is the right one for this brief: two-thirds of the RL prompts have no reference, the rubric gives the judge a fixed meaning for "4", and the expectation makes a two-rollout group informative. The cost is half the chips and one prefill per rollout, which leaves the policy only four chips; the fragile parts are rubrics from a 27B model that nobody audited and a 12B judge that a 2B policy could learn to flatter, which the team did not test. Against the alternatives: 3rd place's TF-IDF is free and runs on the CPU but rewards resemblance to one teacher trace; 5th place's on-policy distillation is denser (a signal per token) but needs a trained teacher. G-RaR is the one that rewards meeting a criterion rather than resembling a reference, and its recipe (pre-generated rubrics, a digit-logit expectation, a judge on its own mesh) transfers directly to any team with one accelerator pod and an unverifiable task.

## 7. Places 2 to 6 in depth

### 2nd: Pinocchio-1B, three acts in one session (David Babu)

Host: "excellent write-up and notebook, sophisticated pipeline and high quality video". Gemma 3 1B through SFT, SimPO and GRPO inside one session, with custom safetensors converters to hand checkpoints between trainers.

- **Act I, SFT distillation.** 70k prompts over 17 domains, traces from gpt-oss-120B. Gemini labels each prompt as one of 34 task types (for example `arithmetic_word_problem`, `creative_ideation`), and the label is prepended to the trace ("This is a logic deduction task..."). The author calls it a "virtual MoE": the 1B model announces the task before reasoning, which acts as a router into the right habits. A Gemini 2.0 Flash filter, "NoseCheck", drops weak teacher answers. The author's verdict on this stage: better accuracy and format, "minor formatting issues" left.
- **Act II, SimPO.** A custom loss injected into Tunix's `DPOTrainer`, with length normalisation and label smoothing 0.1. The motivation is stated precisely: DPO needs a reference model, which doubles memory, and DPO's summed log-probabilities tended to increase verbosity on a small dataset. The pairs (the "Polisher" set) come two ways: several samples from an SFT-trained student, scored by the judge, with the highest-margin sample as chosen and the lowest as rejected; and a perfect teacher answer as chosen against a poor student answer with a large reward gap. The [DPO post](/blog/machine-learning/large-language-model/fine-tuning-llm-with-dpo) explains the loss SimPO modifies.
- **Act III, GRPO.** NoseCheck again, now as the reward: correctness 0 to 1, reasoning quality 0 to 10, penalties for fatal flaws (hallucination, factual error, looping, incomplete answers, format violations), plus format. `num_generations=8`, `beta=0.07`, and an asynchronous, semaphore-limited judge client at about 1,000 evaluations per minute.

![Pinocchio-1B's two kinds of SimPO pair: four student samples scored by the judge with the best as chosen and the worst as rejected, and a correct teacher answer as chosen against a poor student answer](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-29.webp)

![Pinocchio-1B: SFT, SimPO and GRPO in one session; team-reported accuracy 57% to about 72%, hallucination about 36% to about 8%](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-9.webp)

**What it reported.** On 1,000 held-out samples: accuracy 57% to about 72% (the headline "15% improvement" is 72 − 57 = 15 points, which checks), trick questions 23% to 72%, numerical reasoning +193% and scientific understanding +190% (relative, with no base rates given), format 98.7%, reading-comprehension hallucination about 36% to about 8%. The author also reports a regression on math and code, an "alignment tax". The entry also submitted a multi-session model for the optional +15, and a video of about 5 minutes against the 3-minute rule, which the author asked judges not to penalise.

**Why it worked here.** Each act fixes what the previous one leaves broken. SFT installs the format and the task label; SimPO removes verbosity without a reference model's memory, so the 1B policy has room for 8 rollouts; only then does the expensive judge spend its calls on content. The hallucination number is the one a human grader notices first on a summary.

**Assessment.** The task-label prefix is the cheapest idea here and the most transferable: one sentence of output buys the small model a mode switch, and 5th place arrived at the same idea independently. The judge reward is the main lever and the main fragility: it depends on an external API inside the training loop, and the evaluation set is the team's own, scored by a judge from the same family, so the 15 points are an upper bound until someone re-scores them. The math and code regression is honest and important: a 1B model trained mostly on judged prose trades away exactness. Against 1st place, Pinocchio has more evidence and more stages, but a less self-contained reward. David Babu also won in the [gpt-oss-20b red-teaming challenge](/blog/machine-learning/learn-from-kaggle/kaggle-gpt-oss-red-teaming-challenge-findings).

### 3rd: IDEA-E, curriculum GRPO with a CPU-side reward (Kevin Power)

Host: "comprehensive ablation study, well designed curriculum learning strategy and excellent report".

- **Scaffold.** Identify (what kind of problem, goal, constraints), Define (lock assumptions and success criteria), Ethics (OK, needs constraints, or refuse), Act (minimum steps), Explain. Adapted from a hospital's ethical decision-making framework; the Ethics step is a safety gate that runs before any action.
- **Data.** 27,198 traces over 9 benchmarks from DeepSeek-Reasoner at temperature 0.4, reviewed by GPT-4o-mini for consistency, kept only if the answer matched ground truth, with failures retried at temperatures 0.6, 0.8 and 1.0 and about 400 fixed by hand; each tagged difficulty 1 to 3 by the teacher.
- **GRPO** on Gemma-2-2B-IT: LoRA r=64, α=64, G=2, β=0.08, ε=0.2, LR 1e-6, micro batch 1, 15,000 steps, about 9 hours on a Colab TPU v6e-1. The final model was trained on the Kaggle v5e-8 across two sequential runs totalling 23,000 steps (0 to 12k, then 12k to 23k).
- **Reward, four terms added.** Answer: 4.0 exact, 3.5 correct multiple-choice or boolean, 2.5 substring, 1.25 to 3.5 for numbers within 5% or 10%, else 0. Format: 0.75 for the exact structure, ±0.0625 per outer tag. Scaffold: −0.05 per missing section marker, floored at −0.25. Reasoning: **2.25 × TF-IDF cosine between the response's reasoning and the teacher trace**, with the vectoriser fitted on the whole dataset, so it runs on CPU and never blocks the TPU.
- **Curriculum.** Phase A stabilises the output structure; B ramps difficulty linearly; C reweights benchmarks inversely to their recent reward (weak-bucket remediation); D samples evenly with a replay buffer against forgetting.

![IDEA-E ablation: answer-only reward +7.5 points, the TF-IDF reasoning reward lifts it to +28.0, the curriculum to +32.0](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-10.webp)

**The ablation**, at 15k samples on 400-item held-out sets per benchmark: answer-only reward +7.5 points over baseline; adding the reasoning reward +28.0; adding the curriculum +32.0. In absolute terms, v1 without TF-IDF scored 35.5% and v3 with it 56%, the same 20.5 points. A fourth variant replaced TF-IDF with an LLM process-reward judge (DeepSeek through the API, since Colab memory ruled out a local one) and "offered limited advantage over simple TF-IDF comparison given comparable compute time". Formatting was above 98% on every trained run.

**Why it worked here.** With G=2 the group is tiny, so a reward that almost never ties matters more than a precise one, and a TF-IDF cosine against a verified trace never ties. The answer reward alone is sparse on hard items; the reasoning term gives partial credit for being on the teacher's path, which, in the author's words, lets the model "connect good reasoning with correct answers".

**Assessment.** This is the contest's most useful number: a similarity computable in microseconds carries 20.5 of the 32.0 points, the curriculum 4.0. Two caveats temper it. The ablations ran on a single Colab chip and score below the final runs, so the deltas are directional, and the 23,000-step final model spans two runs, which sits awkwardly with a single-session rubric. TF-IDF also rewards lexical resemblance to one trace, which suits benchmarks with a verified path and says nothing about a poem. As a pattern it transfers very well: before paying for a judge, measure a free dense reward against it, as this entry did and found the judge not worth its compute.

### 4th: SandSpec, the 9-word writeup

SandSpec's writeup reads, in full: "A pipeline that fine-tunes Tunix on how to reason." The 177-second video has no description and its transcript could not be retrieved. Yet the host cited "exceptional model quality and clear write-up". **Everything below comes from a copy of the submission notebook published under the host's account** ([windmaple/mattys737-sandeeplleb-submission](https://www.kaggle.com/code/windmaple/mattys737-sandeeplleb-submission)), not from the team's writeup; that it is the judged run is an inference. Code cells in my source pull were truncated, so some settings may be incomplete.

![Four 9-hour session lanes to scale: SandSpec trains SFT, DPO and two GRPO stages in 2 h 17 min and leaves most of the session unused, IDEA-E fills about 9 h with GRPO, Gemmatron's 2 h SFT plus 7 h GRPO already reach the limit before its SFT-2 stage, and Gemma3Think spends 30 min on SFT and about 7 h on GRPO](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-7.webp)

- **Model.** Gemma 2 2B IT on a v5e-8, LoRA rank 64, alpha 64 on attention and MLP.
- **Stages and stated time.** SFT 22 min on about 3,000 records; DPO 16 min on about 5,800 pairs; GRPO on about 4,500 GSM8K problems, 56 min; GRPO on about 2,500 extra-domain problems, 43 min. Total 137 minutes, a quarter of the cap.
- **SFT data.** Public instruction sets across math, code, writing, summarisation, puzzles and science, rewritten by Gemini-2.5-Flash into the XML, deduplicated, weighted toward instruction following and creative writing.
- **DPO data, the distinctive part.** Round 1: answers from Gemma-2-2B-IT, Gemma-3-4B-IT and Gemini-2.0-Flash ranked by Gemini-2.5-Flash. Round 2: train an offline Gemma on round 1, run it on unseen prompts, harvest its *own* failures and add them as pairs. Preference data aimed at the non-verifiable domains, mined from the model's actual mistakes.
- **Hyperparameters printed.** SFT LR 2e-5, effective batch 32. DPO β 0.2, LR 3e-6. GRPO 4 generations, β 0.08, ε 0.2, LR 3e-6, temperature 0.9. Mesh chosen per algorithm: FSDP (8,1) for compute-bound SFT and DPO, tensor parallel (1,4) for decode-heavy GRPO.
- **Rewards, no judge.** Math: exact format 3.0 + approximate format 2.0 + answer 3.0 + numbers 1.5, a 9.5-point maximum. Extra domains: one 1.0-point reward, format 0.4 + accuracy 0.4 + heuristic reasoning quality 0.1 + bonus 0.1.
- **Evaluation.** A held-out set run greedily after every stage; no score reported.

![SandSpec's two-round DPO loop: ranked pairs from three models, then pairs mined from the model's own failures](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-11.webp)

**Why it worked here:** DPO is the cheap way to move a model on writing and summaries, because the judge's work is done offline and the session only pays 16 minutes. Round 2 aims those minutes at the mistakes this exact model makes. The GRPO stages then only have to polish math, where a rule reward is exact.

**Assessment.** The uncomfortable lesson: model quality is 45 points on a set nobody saw, and a clean pipeline with failure-mined DPO beat many better-documented entries. Failure mining is the transferable idea; it is how production preference data is built, and it costs only an offline generation pass. What cannot be assessed is how much each stage contributed, since no stage reports a score, and the unused six-plus hours suggest the recipe was tuned for reliability over a full session, which is itself a defensible choice under a judged re-run.

### 5th: On-Policy Distillation from scratch (Shanai Nair)

Host: "algorithmic innovation (implemented OPD from scratch) and very sophisticated training pipeline".

- **Data split.** The writeup describes 160k prompts: 16k held out for evaluation, 100k seeding teacher SFT traces, and 32k each for DPO and RL with a 4k overlap. Those parts add to 176k (16 + 100 + 60), not 160k, so one count is off; the writeup does not resolve it. Student SFT reuses the 25k teacher validation set.
- **Teacher (Gemma 3 4B), trained offline and published.** Full SFT on 100k gpt-oss-120B traces written in deliberate "baby steps", so a small model spreads computation over more tokens (LR 2e-5, 10% warmup, cosine, effective batch 128; final validation loss 0.79, 75% next-token accuracy). DPO: 5 samples per prompt at varied temperature and top-p, ranked by an LLM judge, pairs (1st, 3rd) and (1st, 5th), about 57k pairs, length-normalised DPO. RL: the judge scores several samples *jointly* on a 1 to 100 scale, a modern GRPO variant.
- **Student (Gemma 3 1B), inside the session.** Full SFT (train loss 1.25 after about 800 steps, against the teacher's 0.86 on the same data), then **on-policy distillation**: the student samples, the teacher scores every token of the student's own text.
- **Two failures, two fixes.** The textbook reverse-KL loss first collapsed into loops ("a-the-a-the") mid-completion, fixed by PPO-style advantage estimation instead of plain importance sampling. Then the student learned to cut its loss by emitting end-of-sequence right after its plan, because large teacher-student gaps make most advantages negative; fixed with token-level advantage normalisation. The final loss is a clipped policy-gradient update whose per-token advantage is the batch-whitened, clipped, negative reverse-KL gap.

![Illustrative token strip: the 1B student writes, the 4B teacher scores every token, the disputed token gets the biggest correction](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-12.webp)

**Evaluation.** The field's most careful: an LLM judge *ranks* sampled completions on 16k held-out prompts, for three teacher checkpoints and for SFT against SFT plus OPD; win rates are in the writeup's charts, not its text. Reverse KL from student to teacher converges to about 0.3. The [on-policy distillation post](/blog/machine-learning/large-language-model/on-policy-distillation) explains why sampling from the student fixes plain SFT's exposure bias.

**Why it fit the cap.** The expensive work happens offline and is legal, because only the student must train inside the session. OPD then gives a dense signal on every token for every task, poem included, with no judge call at train time; the student also classifies the task and picks a mode (a "five Ws" template for summaries, many ideas then a favourite for ideation).

**Assessment.** This is the strongest answer to "dense reward for unverifiable tasks", since the teacher is the reward and it speaks on every token. Its cost is a whole offline teacher pipeline, and its ceiling is that teacher. The two failure fixes are the part worth copying, because anyone implementing OPD with small groups will hit both. The author's own limitation is the honest close: the model is "far better suited to creative writing, ideation, and summarization than to mathematical or logical problem-solving", and "you get what you optimize for". Against 1st place: denser signal, no judge on the TPU, but a much longer pipeline and no reported comparison against RL on the student.

### 6th: Gemma2-Deep, seventeen rewards (Kevin Bönisch)

Host: "creative reward design and well-made video". Pure GRPO on Gemma2-2b-it with LoRA and a frozen reference for the KL penalty; no SFT stage is described. The writeup defers hyperparameters to the notebook, which could not be pulled, so rank, LR, steps and TPU time are unknown here.

- **Data, Deep-CoRGI.** 100k+ tasks unified from the a-m-Team distilled reasoning collection into question, answer, thought and prompt fields, mostly capped at 10,000 per source (PRIME 14,834 is the largest; AIME 58 the smallest).
- **A learned process reward, CoRGI-ThoughtTeacher.** The author corrupts each trace (deleted sentences, shortened reasoning), asks Gemini which version is better, with a confidence and a short reason, and trains an encoder with a linear head to score (prompt, reasoning). It never sees the answer.
- **Reward functions split by task type and by span.** Some score only the reasoning, some only the answer, some their interaction (order, no marker leakage). They include format checks worth up to 3 each, a reasoning-length band, a **reasoning-budget reward from −1.5 to 3 inspired by Nemotron 3's thinking budget** so verbosity first pays less, then costs, and domain heuristics (hypothesis, test and fix for code; derivation signals for math). The table lists 17 rows, but one name, `reward_answer_length_band`, appears twice, and the results table has 16 components.

![Gemma2-Deep: a reward model trained on original versus corrupted traces; total reward 6.60 to 10.63 while its own component fell](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-13.webp)

**What it reported.** Mean total reward on the reward suite itself rose from 6.599 to 10.633 (+61.1%), and its standard deviation halved; writing rose most (+87.8%). I summed the per-component deltas: they add to +4.033, matching the headline. Of that, the five format components carry +2.881 (71%), length and the reasoning budget +0.973 (24%), and everything that touches content +0.179 (4%). The ThoughtTeacher component *fell*, 0.090 to 0.080, and the author says "I should have increased the weight of the CoRGI-TT more".

![Waterfall from 6.60 to 10.63 total reward: format components +2.88, length and reasoning budget +0.97, content and domain signals +0.18, with the ThoughtTeacher reward slipping from 0.090 to 0.080](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-28.webp)

**Why it worked here.** Starting from the IT model without SFT, the first thing GRPO can find is the format, and 17 dense, cheap rule rewards make the format and length easy to find within a session.

**Assessment.** The judges cited the idea, a reward for reasoning quality that needs no reference answer and no judge at train time, since Gemini is only called offline to label pairs. The measurement says that idea barely shaped training: 96% of the gain is format and length, measured on the training reward rather than on held-out quality. Seventeen hand-weighted terms are also a tuning surface nobody can ablate in 9 hours. The transferable parts are the corrupted-trace trick for building process-reward pairs without human labels, and the reasoning budget as a reward; against 3rd place's single TF-IDF term, this is more machinery for less measured gain.

## 8. The nine Honorable Mentions, by family

![Reward designs for answers with no reference, placed on one axis of extra training-time machinery: DoD's policy likelihood needs nothing, IDEA-E's TF-IDF and two embedding cosines run on CPU, Gemma2-Deep trains a small reward model, Pinocchio and 4-Tier call the Gemini API, and G-RaR runs a 12B judge on the same TPU](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-8.webp)

The field's answers to the poem problem, ordered by cost.

### No RL at all: Yuchen20 and Green

**Yuchen20, "SFT First, DPO Second" (HM).** Two LoRA stages on Gemma 2 2B IT in one Kaggle TPU notebook. Stage 1 is SFT at **8,192 tokens** on a filtered single-turn subset of `allenai/Dolci-Think-SFT-7B`, with its `<think>` tags rewritten to `<reasoning>`, plus about 25% `HelpingAI/Dhanishtha-2.0-SUPERTHINKER` for summaries and ideation. The filters drop multi-turn rows, malformed tags, multilingual and safety-heavy sources, and rebalance away from math and code. One filter is a fix for an observed failure: early models produced "endless reasoning", paragraph after paragraph of "another idea is…" that never reached an answer, so the author **raised the share of short, direct Q&A** to teach the model to stop. Stage 2 is DPO capped at **4,096 tokens** on filtered `allenai/Dolci-Think-DPO-7B`, whose chosen side comes from a Qwen3 32B reasoner and rejected side from a 0.6B one. Its stated job is to iron out style drift between mixed teachers, not to teach correctness. Hyperparameters came from "a small feasibility sweep for TPU memory" and live in the notebook.

![Illustrative DPO pair for the prompt "Tell a short joke about coffee": the chosen response from a 32B reasoner reasons in two lines and answers with one joke, the rejected response from a 0.6B reasoner loops "another idea is" three times and never answers; SFT at 8,192 tokens, then DPO capped at 4,096](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-26.webp)

**Why no RL.** The writeup gives two reasons. Reproducibility: the judged tasks have no verifier, an in-process judge "would not fit" and an API judge adds non-determinism. Efficiency: the author's GSPO runs were "highly sensitive to reward design" and reward-hacked (repetitive loops, rambling under a length reward), and RLVR taught the format less sample-efficiently than SFT. Evaluation is qualitative only: greedy decoding on a probe set checking tag compliance, reasoning-answer mismatch and runaway verbosity, the favourite probe being "Tell a short joke about coffee". The practical lesson in the writeup is an error message: an unpinned Tunix install broke LoRA sharding late in the contest. A multi-session model was submitted for the +15.

**Assessment.** The DPO data choice is clever: pairs from the same prompt where the only difference is teacher size give a clean "reason like the big model" signal for free. The length-shaping filter is the most transferable fix in the HM group, because endless reasoning is the default failure of small reasoners. The weak point is evidence: no held-out number exists, so the case against RL rests on the author's own GSPO runs, and 1st place showed the memory objection was solvable.

**Green, "Optimized Tunix" (HM).** The writeup is about 120 words and points to the notebook, where the real work sits. Stock Tunix full fine-tuning ran out of memory above 1,024 tokens, so the author forked Tunix and added flash attention, cut-cross-entropy and full-model rematerialisation ("four days of vibe coding", no prior JAX), saving "over 100 GB" so a full fine-tune fits at batch 64 and context 4,096 ([PR 966](https://github.com/google/tunix/pull/966)). Model choice was measured: a quick harness found Gemma 2 2B "significantly better than Gemma3-1b in almost every way", and an early continued-pretraining run on the base model regressed benchmarks by over 50%, so the final recipe starts from the IT model. Stage 1 full fine-tunes on about 0.5B tokens of long-reasoning rows (about 100k bin-packed rows averaging 4,000 tokens, keeping rows whose thinking is longer than the answer). Stage 2 is SimPO on about 25k rows with GLM 4.7 writing the chosen side, and synthetic thinking traces for non-STEM prompts because raw traces were "bloated". GRPO was rejected outright as "repeatedly shown to not converge for small models". The stages would not chain reliably in one notebook (wandb and Hugging Face bugs), so judges were asked to fall back to stage 1.

![Context to scale: stock Tunix full fine-tuning fails above 1,024 tokens, Green's fork trains at 4,096, Yuchen20's SFT at 8,192](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-14.webp)

**Assessment.** Green's contribution is to the library, not the leaderboard: the fork turned full fine-tuning at 4K context from impossible to routine and went upstream, which is worth more to the next contest than any one model. As a recipe it is the riskiest HM: the judged artifact may be stage 1 only, some SimPO prompts came from evaluation sets (the author says so), and the evaluation could not say what SimPO did. Both no-RL entries bet that, for a 2B model in 9 hours, long well-chosen traces teach more than a sparse reward. The bet bought an HM each, not a place, and neither reports a held-out number against a baseline.

### RL, then distill the RL back into SFT: Gemmatron and Glassbox

**Gemmatron-Tunix, One_Horizon (HM).** The writeup is prose only; the numbers come from the team's [notebook](https://www.kaggle.com/code/kkfkmf/gemmatron-final-submission). Gemma-2-2B-IT with LoRA rank 32 and alpha 64 in every phase. **SFT-1** teaches the tags on 4,095 synthetic examples averaging 496-word traces: STEM and coding 33%, creative ideation and writing 25%, general instructions and summarisation 20%, contrastive "unsolvable or ambiguous" prompts 15% (600 examples that teach refusal when a premise is flawed), and atomic logic 5% (Knights and Knaves, LSAT style). The stated shares sum to 98%. **GRPO** then runs on verifiable questions with **deterministic verifiers only** (answer correctness, constraint satisfaction, refusal correctness, format); the team rejects learned or judge rewards to avoid models "sounding smart but wrong". GRPO LR 1e-5, batch 1, 6 generations, β 0.04, "the sweet spot for maintaining the reasoning format without collapsing the creative search". **SFT-2** harvests the best-of-N GRPO rollouts, ranks them by reward, keeps the top and fine-tunes on them, compressing RL gains into a stable supervised policy.

![Gemmatron's data: SFT-1's 4,095 examples by domain, with a 15% slice of 600 unsolvable prompts, and a GRPO set stated as 1,244 questions whose itemised parts (500 GMAT, 400 truth tables, 100 safety) cover only 1,000](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-27.webp)

Two numbers do not reconcile. The GRPO set is described as 1,244 questions, but its listed parts (500 GMAT with A to E option extraction, 400 truth-table logic, 100 safety where refusal is the correct state) sum to 1,000. And the notebook budgets about 2 h of SFT and 7 h of GRPO, which fills the session before SFT-2 starts. No evaluation numbers are reported.

**Assessment.** The 15% of unsolvable prompts is the idea to copy: it makes refusal a verifiable target, so a rule reward can grade safety. Building every GRPO question to have a deterministic answer (option letters, truth tables) is the cleanest way to avoid a judge. The RL-then-SFT loop is plausible but unmeasured here; without a GRPO-checkpoint row, nobody can tell whether SFT-2 kept the gains or diluted them.

**Project Glassbox, OINK BOINK (HM).** The same shape on the Gemma 2 2B **base** model: SFT on 50k rows at exactly 10k per domain, GRPO on a hand-cleaned 5,000-row subset, then self-distillation keeping 10 to 15% of about 4,000 candidates. Penalties for reasoning under 20 characters and for n-gram repetition were added after the model learned empty `<reasoning></reasoning>` shortcuts and phrase loops.

![Self-distillation funnel: about 4,000 GRPO samples, 10 to 15 percent kept, merged back into SFT](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-15.webp)

The logic is that an RL policy is noisy at sampling time, while an SFT model trained on its best outputs keeps the gains and samples more stably. Neither team measured whether the final SFT pass beat the GRPO checkpoint it came from. **Assessment:** Glassbox's anti-shortcut penalties are the reusable part; any rule reward on a format invites empty tags, and these two penalties close the two cheapest exploits.

### Trainer surgery: TraceCraft

**TraceCraft, Mohammad Shadab Alam and Ng Wei En (HM).** GRPO only, on Gemma 3 1B IT, starting from the starter notebook and monkey-patched into **2-GRPO** (group size 2, a contrastive reading of GRPO) plus **Dr. GRPO**, which removes the length and std normalisation that favours long wrong answers, with KL and the reference dropped to save compute. Data: 12,961 training rows (GSM8K 7,138, UltraChat 4,901, WritingPrompts 443, MBPP 326, XSum 79, HumanEval 60, HumanEvalPack 13, CNN/DailyMail 1; these sum exactly) and 1,441 evaluation rows, long-input samples dropped. gpt-oss-120b wrote compact baseline traces (JSON-structured for code: task, constraints, plan, verify), and a cosine bonus fires when generated reasoning matches the teacher trace above 0.5. Training sorts by length as a curriculum (short assumed easy) and buckets by length to cut padding. The ablation over trainer × curriculum and bucketing × LoRA rank {32, 64} picked 2-GRPO + Dr. GRPO, curriculum on, rank 32; the full grid was not run "due to time". The [beyond-GRPO post](/blog/machine-learning/large-language-model/beyond-grpo-dapo-dr-grpo-gspo) derives Dr. GRPO; here is the bias in one toy:
```python
# Illustrative toy, not TraceCraft's patch: the per-token weight a GRPO-style
# loss puts on each token of a response, with and without the 1/|o| length
# normalisation and the per-group std division that Dr. GRPO removes.
import math

rewards = [1.0, 1.0, 0.0, 0.0]          # two right, two wrong
lengths = [120, 150, 90, 480]           # tokens; the last wrong answer rambles
mean = sum(rewards) / len(rewards)
std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))

print(f"{'resp':>4} {'reward':>6} {'len':>4} {'GRPO w/token':>13} {'Dr.GRPO w/token':>16}")
for i, (r, n) in enumerate(zip(rewards, lengths)):
    adv_grpo = (r - mean) / std          # scaled by the group's std
    adv_dr = r - mean                    # Dr. GRPO: no std division
    w_grpo = adv_grpo / n                # spread over this response's own length
    w_dr = adv_dr / max(lengths)         # Dr. GRPO: one constant for everyone
    print(f"{i:>4} {r:>6.1f} {n:>4} {w_grpo:>13.5f} {w_dr:>16.5f}")
```

```console
resp reward  len  GRPO w/token  Dr.GRPO w/token
   0    1.0  120       0.00833          0.00104
   1    1.0  150       0.00667          0.00104
   2    0.0   90      -0.01111         -0.00104
   3    0.0  480      -0.00208         -0.00104
```

With per-response length averaging, the 480-token wrong answer is penalised about 5.3 times less per token than the 90-token one (0.01111 / 0.00208). Rambling is cheaper than being briefly wrong, so a small model drifts long. Dr. GRPO gives every token the same magnitude. TraceCraft's own lesson: small trainer details "skew gradients as much as the reward does".

![Illustrative toy: GRPO penalises a long wrong answer about 5.3 times less per token; Dr. GRPO weights every token equally](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-16.webp)

**What it reported.** A per-source table on its own held-out split, labelled "expected": accuracy and format for GSM8K 60.47% and 97.13%, UltraChat 90.35% and 99.07%, WritingPrompts 9.09% and 100%, HumanEval 66.67% and 88.89%, MBPP 87.50% and 93.75%, XSum 22.22% and 100%. No baseline row is given. Text "accuracy" means cosine above 0.5 against the reference, so UltraChat's 90% is a soft match, and the small sources are tiny (WritingPrompts' 9.09% is 4 of 44 evaluation rows; HumanEvalPack's 100% is 1 of 1).

**Why it worked here.** Group size 2 halves rollout cost, dropping the reference frees the memory a second model would take, and Dr. GRPO stops a 1B model from drifting long when most of its rollouts are wrong. Those three choices let the smallest model in the field train with no SFT stage inside one session.

**Assessment.** The team's own lesson is the right one: small trainer details "skew gradients as much as the reward does", and their second lesson, that a teacher-style reward needs coupling to correctness on math, is a warning anyone using a similarity reward should take. Dropping KL is the fragile choice: it worked with a cosine anchor to teacher traces, which plays part of the reference model's role, and would be riskier with a judge reward. 1st and 3rd place also ran G=2, so three winners independently found the smallest group worth its savings; TraceCraft is the one that also fixed the length bias that a small group makes worse.

### Judge-free dense rewards: Gemma3Think and DoD

**Gemma3Think.** Citing "Small Models Struggle to Learn from Strong Reasoners", Keegan Carey synthesised **short** traces with Qwen3-14B. One category-aware reward routes each of 9 categories to a strategy; the semantic one is 40% all-mpnet-base-v2 cosine to the reference + 15% length + 25% reasoning + 20% format, on CPU in about 20 ms. GRPO: LoRA r32/α64, LR 5e-6, β 0.2, 4 generations. The failure log is the best in the field: LR 1e-6 learned nothing; a separate format reward saturated at 99%, leaving loss near 0 until format was folded into a 20% bonus; one LoRA adapter shared across SFT and GRPO made the model forget its tags.

![Gemma3Think's nine data categories routed to four reward strategies, with the semantic strategy's 40/25/20/15 weights](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-18.webp)

**Assessment:** the 20 ms CPU reward is the cheapest semantic signal any winner used, and folding the saturated format reward into a 20% bonus is the fix every SFT-then-GRPO team needed. Like TF-IDF, a cosine to one reference rewards resemblance, so it is strongest where the reference is a good answer and weakest on open writing.

**DoD.** Math gets rule-based rewards. Everything else gets an **RLPR-style probability reward**: the policy's own likelihood of the reference answer, teacher-forced after its reasoning, minus a prompt-only baseline. Reasoning that makes the reference more probable earns reward, with no judge model. The SFT data mixes long and short CoT at 1:4, because pure long CoT made the model overthink easy GSM8K items.

![Illustrative DoD reward: reasoning that lifts the reference's probability from 0.20 to 0.45 earns 0.25](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-17.webp)

Of all the answers to the poem problem, this is the cheapest: one extra forward pass of the model already in memory. Its weakness is that it still needs a reference text, so it rewards resemblance to one good poem, not quality.

### Rubrics and judges: Rubric-Guided Writing and 4-Tier

**Rubric-Guided Writing.** An LLM turns each writing task into weighted criteria tiered Essential, Important and Bonus, plus negative Penalty rubrics; math content counts fully only above a correctness threshold. Which model scores the rubrics during RL is not stated. Greedy results: MATH-500 6.2 to 28.0 (+21.8), HellaSwag 34.6 to 38.6 (+4.0). The claim that more *writing* RL raised *math* rests on one seed with no control for simply training longer.

![Rubric-Guided Writing by stage: MATH-500 6.2, 17.4, 19.2, 28.0 and HellaSwag 34.6, 37.2, 35.4, 38.6](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-19.webp)

**Assessment:** tiered rubrics with explicit penalties are the most structured judge prompt in the field and the same idea 1st place used with one metric per task. The evidence is the weak point: one seed, no matched-compute control.

**4-Tier.** GRPO only on Gemma 2 2B IT, 1,125 steps on a (2,4) FSDP + TP mesh. Format +0.5 (deliberately weak), reasoning quality ±1.0 from Gemini 2.0 Flash over five weighted rubrics, correctness ±1.0, and a conciseness band. An MD5 response cache hit 85%+ and cut failed judge calls from about 15% to under 1%. Data is 70% non-verifiable by design (3,500 of 5,000).

![4-Tier reward ranges: format +0.5, reasoning and correctness minus 1 to plus 1, and a word-count conciseness step chart](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-20.webp)

**Assessment:** the design choice worth copying is the weak format tier: it is there to break ties, not to be the thing GRPO optimises. The response cache is the other: an API judge is affordable only if repeated rollouts are not re-scored. The cost is the same external dependency Pinocchio carries, and the 85% hit rate also says many rollouts were duplicates, which wastes the group.

## 9. The other 298 writeups, by recipe

The writeups tab holds **313 published writeups**, enumerated through Kaggle's search API on 2026-12-07 (the competition metadata now reports 315 submissions). **313 writeups found, all covered**: the 15 prize winners above in depth, and the other 298 grouped below by a keyword sort of each writeup's text. The groups are approximate; the total is exact. Every one is reachable from the [writeups tab](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups).

![All 313 published writeups by recipe; GRPO without SFT is the largest group at 88](/imgs/blogs/kaggle-tunix-hack-reasoning-winners-21.webp)

| Recipe (keyword sort, approximate) | Writeups |
| --- | --- |
| GRPO-family RL, no SFT stage named | 88 |
| SFT or distillation only, no RL | 70 |
| SFT, then GRPO | 54 |
| A preference stage (DPO, SimPO or ORPO) somewhere | 25 |
| RL with an LLM judge or rubric reward | 6 |
| Training mentioned, recipe unclear | 15 |
| No training described (apps, tutors, demos) | 35 |
| Empty or placeholder | 5 |
| **Total, excluding the 15 winners** | **298** |

Three patterns stand out. **The starter shaped the field:** the largest group is GRPO straight from the IT model, the starter notebook's recipe, yet only 4 of 15 winners (3rd, 6th, TraceCraft, 4-Tier) skipped SFT, and each of those four paired it with an unusually dense reward. **Judges were rare:** 6 of 298 put an LLM judge or rubric in the reward, against 5 of 15 winners. **About one entry in eight missed the brief:** 35 describe an app or tutor with no post-training at all.

A few non-winning ideas deserve a sentence. [Shadows-Gemma-3-1B](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/shadow-gemma-1b) distilled top-20 log-probabilities from Gemma 3 4B IT on 1,569 samples in under ten minutes, and [KD-FORMATGRPO](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/kd-formatgrpo) did top-64 logit distillation, then used GRPO only to restore the format. [CURE-GRPO](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1766255740138) trained critique-and-refine with no external evaluator. [GemmaX](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/introducing-gemmax) took GRPO to chemistry, molecular editing in the style of FutureHouse's ether0. [Tunix TraceForge](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/tunix-traceforge-teaching-gemma-to-show-its-work) fit a reproducible run into one minute of TPU. [From Calculator to Thinker](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1766099354773) reported 60.0% on a mixed math and logic set with multitask GRPO.

## 10. What the host and the forum taught everyone

- **The winners thread is the authority on places.** The Developers Blog recap files 5th and 6th under Honorable Mentions; the winners thread and prize data give them 10,000 USD each.
- **Pin your library.** An unpinned Tunix install broke Yuchen20's LoRA sharding late in the contest.
- **The library improved because of the contest.** Green's fork went upstream as a PR.
- **Checkpoint plumbing was a hidden tax.** Pinocchio wrote its own converters; Green saved safetensors only because Orbax hung.

## 11. What did not work

| Attempt | Who reported it | What happened | My read |
| --- | --- | --- | --- |
| GRPO without SFT warm-up | 1st (as argument) | Rewards near zero, noisy gradients, risk of collapse | An argument, not an ablation; 3rd, 6th and TraceCraft skipped SFT and placed or got an HM, each with a dense reward that does SFT's job |
| Separate format reward after SFT | Gemma3Think, 4-Tier | Saturated; model wraps base answers in tags | General: a reward every rollout earns gives zero advantage; fold it into a bonus or gate |
| GSPO with a length reward | Yuchen20 | Reward hacking: loops, rambling | A length reward without a content term is an invitation; 6th's budget reward caps it from both sides |
| GRPO on small models | Green | "Repeatedly shown to not converge"; dropped RL | Contradicted by 13 RL winners; true for sparse rewards, not for dense ones |
| Mis-scaled KL penalty | TraceCraft | "Often hurt"; removed KL and the reference | Fine with a teacher-similarity anchor; riskier with a judge reward that can be gamed |
| Learned process reward at low weight | 6th | Its own score fell 0.090 to 0.080 | A reward that carries 4% of the total gets optimised last; weight it or drop it |
| LLM process-reward judge instead of TF-IDF | 3rd | "Limited advantage" at comparable compute | The most transferable negative result: measure the free reward first |
| Uniform sampling over mixed benchmarks | 3rd | High reward variance, early plateau | A curriculum bought 4.0 points; cheap, but competition-sized evidence |
| Plain reverse-KL on-policy distillation | 5th | Loops mid-completion, then early end-of-sequence | Both fixed with standard PPO details; anyone doing OPD with small groups will hit them |
| DPO with summed log-probabilities | 2nd | Verbosity rose on a small dataset | SimPO's length normalisation fixes it and drops the reference model's memory |
| Rule rewards without anti-shortcut terms | Glassbox | Empty reasoning tags and phrase loops | General: every rule reward on format needs a minimum-content and a repetition check |
| One LoRA adapter for SFT and GRPO | Gemma3Think | Forgot the tags | Specific to adapter reuse; merge or freeze the SFT adapter before RL |
| Continued pretraining on the base model | Green | Benchmarks regressed by over 50% | Too little compute to recover from; start from the IT model in a 9-hour budget |
| Pure long CoT for SFT | DoD | Overthinking easy GSM8K items | Same lesson as Yuchen20's length shaping: mix in short answers so the model learns to stop |

## 12. Lessons that transfer

1. **After SFT, the format reward is dead weight.** Fold it into a small bonus or a gate and spend the reward budget elsewhere (Gemma3Think, 4-Tier).
2. **Reward density beats reward sophistication.** TF-IDF to a teacher trace drove most of 3rd place's ablation gain; 1st place's expectation-over-logits is the same idea applied to a judge. Never hand GRPO a reward that ties.
3. **Memory is a layout problem.** "The judge won't fit" was wrong once someone split the mesh. SandSpec chose a mesh per algorithm; Green rewrote attention.
4. **Mine your own model's failures for preference data.** SandSpec placed on model quality without any judge in the reward.
5. **Trainer details are rewards in disguise.** Length normalisation, group size and KL weight moved outcomes as much as reward functions did.
6. **Evidence is points.** Three of the four baseline-reporting entries were placed.

## 13. References

Places and the host's reasons come from the winners thread; this is a judged hackathon with no leaderboard, and every accuracy, win rate and reward number is team-reported from a writeup or notebook, not re-measured.

**Competition**

- [Overview](https://www.kaggle.com/competitions/google-tunix-hackathon)
- [Winners announcement](https://www.kaggle.com/competitions/google-tunix-hackathon/discussion/691572)
- [Evaluation progress thread](https://www.kaggle.com/competitions/google-tunix-hackathon/discussion/670878)
- [All published writeups](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups)
- [Google Developers Blog recap](https://developers.googleblog.com/how-the-community-trained-gemma-to-think-with-tunix-and-tpus/)

**Top-team writeups**

| Rank | Team | Writeup |
| --- | --- | --- |
| 1st | Dubai Chewy Cookie (G-RaR) | [discussion](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1768107128907) · [code](https://www.kaggle.com/code/hojuna/g-rar-from-sft-to-grpo-for-structured-reasoning) |
| 2nd | Distilled Santa (Pinocchio-1B) | [discussion](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1767940008062) · [code](https://www.kaggle.com/code/davidacad10/tunix-gemma-to-pinocchio) |
| 3rd | Kevin Power (IDEA-E) | [discussion](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/idea-e-distillation-with-curriculum-guided-grpo) · [code](https://github.com/kpower7/tunix_hackathon) |
| 4th | SandSpec | [discussion](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1768112993955) · [code](https://www.kaggle.com/code/windmaple/mattys737-sandeeplleb-submission) |
| 5th | Shanai Nair (On-Policy Distillation) | [discussion](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/eliciting-reasoning-via-on-policy-distillation) · [code](https://www.kaggle.com/code/shanainair/eliciting-reasoning-via-on-policy-distillation) |
| 6th | TheItCrow (Gemma2-Deep) | [discussion](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/theitcrow-gemma2-deep-1767955818518) · [code](https://www.kaggle.com/code/kevinbnisch/gemma2-deep-incentivizing-gemma-to-reason) |
| HM | One_Horizon (Gemmatron-Tunix) | [discussion](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/gemmatron-tunix) · [code](https://www.kaggle.com/code/kkfkmf/gemmatron-final-submission) |
| HM | Yuchen20 (SFT First, DPO Second) | [discussion](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1763082571151) · [code](https://www.kaggle.com/code/yuchen2066/to-reason) |
| HM | TraceCraft (Precision Alignment) | [discussion](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1763040229455) · [code](https://www.kaggle.com/code/outliar/hacky-no-kl-cl-true) |
| HM | Green (Optimized Tunix) | [discussion](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/optimized-tunix) · [code](https://www.kaggle.com/code/green000/final-tunix-notebook) |
| HM | OINK BOINK (Project Glassbox) | [discussion](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1764443807640) · [code](https://github.com/Namit-Rana6/GoogleTunixHackathon/) |
| HM | Keegan Carey (Gemma3Think) | [discussion](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/gemma3think) · [code](https://www.kaggle.com/code/keegancarey/gemma-3think-10k-sft-rl) |
| HM | chenchienyi et al. (Rubric-Guided Writing) | [discussion](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1766911313944) · [code](https://www.kaggle.com/code/pakawatpiampatiparn/tunix-hackathon-notebook-submission-final) |
| HM | heissanjay (4-Tier Hybrid Process Rewards) | [discussion](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1766324142382) · [code](https://www.kaggle.com/code/heissanjay/tunix-submission) |
| HM | DoD (DOD Google Tunix Hack) | [discussion](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/dod-google-tunix-hack) · [code](https://www.kaggle.com/code/sangminlee09/dod-tunix-hackathon-notebook) |

**Code and earlier work**

- [Tunix PR 966, Green's memory fork](https://github.com/google/tunix/pull/966)
- [Gemma3Think, Hugging Face blog](https://huggingface.co/blog/chimbiwide/gemma3think)
- [Shadows-Gemma-3-1B](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/shadow-gemma-1b)
- [KD-FORMATGRPO](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/kd-formatgrpo)
- [CURE-GRPO](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1766255740138)
- [GemmaX](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/introducing-gemmax)
- [Tunix TraceForge](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/tunix-traceforge-teaching-gemma-to-show-its-work)
- [From Calculator to Thinker](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1766099354773)

**Papers**

- [Small Models Struggle to Learn from Strong Reasoners (Li et al., 2025)](https://arxiv.org/abs/2502.12143)
- [It Takes Two, 2-GRPO (Wu et al., 2025)](https://arxiv.org/abs/2510.00977)
- [Understanding R1-Zero-Like Training, Dr. GRPO (Liu et al., 2025)](https://arxiv.org/abs/2503.20783)

**Related posts on this blog**

- [Nemotron Reasoning Challenge](/blog/machine-learning/learn-from-kaggle/kaggle-nvidia-nemotron-reasoning-challenge-solutions)
- [AIMO Progress Prize 2](/blog/machine-learning/learn-from-kaggle/aimo-progress-prize-2-published-solutions)
- [gpt-oss-20b red-teaming challenge](/blog/machine-learning/learn-from-kaggle/kaggle-gpt-oss-red-teaming-challenge-findings)
- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [Measuring AGI](/blog/machine-learning/learn-from-kaggle/kaggle-measuring-agi-cognitive-abilities-winners)
- [Fine-tuning LLMs with GRPO](/blog/machine-learning/large-language-model/fine-tuning-llm-with-grpo)
- [Beyond GRPO](/blog/machine-learning/large-language-model/beyond-grpo-dapo-dr-grpo-gspo)
- [Fine-tuning LLMs with DPO](/blog/machine-learning/large-language-model/fine-tuning-llm-with-dpo)
- [On-policy distillation](/blog/machine-learning/large-language-model/on-policy-distillation)
