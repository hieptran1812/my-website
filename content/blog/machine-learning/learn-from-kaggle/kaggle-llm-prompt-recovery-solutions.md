---
title: "LLM Prompt Recovery: how the top 20 teams beat a metric instead of reading minds"
date: "2026-10-28"
publishDate: "2026-10-28"
description: "Kaggle asked 2,175 teams to recover the hidden prompt Gemma used to rewrite a text. The podium was decided by the scoring function: a cubed sentence-t5 cosine, a centroid 'mean prompt', and a word piece called lucrarea. This is what all 29 published solution writeups did, the top 10 in depth, and what transfers."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "prompt-recovery", "sentence-embeddings", "metric-exploit", "adversarial-tokens", "mistral", "gemma", "lora"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 27
---

> **TL;DR.** In LLM Prompt Recovery (Google, spring 2024) you saw a text and Gemma's rewrite of it, and had to guess the instruction Gemma was given. Khoi Nguyen won solo with a private score of 0.7165 by concatenating predictions from three fine-tuned 7B models and appending eight copies of the token `lucrarea`, a vocabulary piece that sits next to the end-of-sequence token in sentence-t5's embedding table and drags any string toward the centre of the scoring space. **Decisive lever: metric insight.** No single model in the winning stack scored above 0.65. **The one lesson:** when the metric is a similarity in a fixed embedding space, read the scorer's actual implementation before you train anything.

![The lever strip: of the five levers that decided Kaggle LLM competitions, Prompt Recovery was won on metric insight](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-1.webp)

The strip above is the series' mental model: five levers (data, retrieval, fitting a big model into a small notebook, test-time compute, metric insight), with the one that decided this competition lit. Prompt Recovery is the cleanest case of the fifth lever in three years of Kaggle LLM competitions. The exploit was not a leak. It was a property of the evaluation that every top team had to discover, understand and optimise against. If you have ever used an embedding model as an automatic judge, this competition is a warning written by 2,175 teams.

This post synthesises every published solution writeup: 29 posts from 26 teams, twelve of them from the top 20. The top 10 get a section each; everyone else gets at least a sentence. Where a team published nothing, I say so and give no invented method.

## 1. The task in 60 seconds

The hosts took a large set of texts, asked **Gemma 7b-it** (the Kaggle `7b-it-quant` variation) to rewrite each one with a prompt they never disclosed, and handed you the pair `(original_text, rewritten_text)`. Your job was to output the `rewrite_prompt`, for example "Rewrite this essay but do it using the writing style of Dr. Seuss".

![The notebook budget and one illustrative data row: one training example, a hidden test of about 1,400 texts, and a scorer built on sentence-t5](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-2.webp)

The card above is everything you were given. Notice the training set: **one example row**. Every team manufactured its own data, usually by generating prompts and texts and running Gemma itself; Kaggle later released "Supplementary Texts Rewritten by GenAI Models".

| Item | Value |
| --- | --- |
| Dates | 2024-02-27 to 2024-04-16 (merger deadline 2024-04-09) |
| Hidden test | "roughly 1,400" texts (the description says "1300+") |
| Public / private split | 15% public, 85% private |
| Notebook | CPU or GPU, at most 9 hours, internet off; runtimes obfuscated by up to 15 minutes |
| External data and models | Allowed |
| Prizes | USD 200,000: 100k, 40k, 20k, 14k, 11k, 10k, 5k for places 1 to 7 |
| Field | 2,175 teams, 2,664 competitors, 43,837 submissions |

A 15% slice of about 1,400 texts is roughly 200 public prompts, the figure the 5th-place team used. That is enough to probe the leaderboard for the *average* hidden prompt, and the average turned out to matter more than any model.

## 2. The metric, with a worked toy score

The scorer embedded your predicted prompt and the true prompt with **sentence-t5-base** (the TensorFlow version on Kaggle Models, `st5-base`) and computed a **sharpened cosine similarity with exponent 3**:

$$
\text{score} = \frac{1}{N}\sum_{i=1}^{N} \cos\big(e(\hat{p}_i),\, e(p_i)\big)^{3}
$$

Here $\hat{p}_i$ is your predicted prompt for row $i$, $p_i$ is the hidden true prompt, $e(\cdot)$ is the 768-dimensional sentence-t5 embedding, and $N$ is the number of test rows. The host's reason for the cube was "to attenuate the generous score given by embedding vectors for incorrect answers": any two English instructions have a fairly high cosine, so the cube stretches the scale.

![Cubing the cosine: confident wrong guesses are crushed, being roughly right everywhere is rewarded](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-3.webp)

Look at the gap between the dashed line and the curve above. The cube is gentle near 1 and brutal in the middle. A toy (my numbers, chosen to match the scale the forum reported):

| Prediction for the pirate-shanty row | Cosine to truth | Score $\cos^3$ |
| --- | --- | --- |
| "Rewrite this as a pirate shanty" (exactly right) | 0.95 | 0.857 |
| "Rewrite this as a formal business memo" (specific, wrong) | 0.50 | 0.125 |
| A generic "improve this text" style string | 0.84 | 0.593 |

Take a model that names the exact style 30% of the time and confidently names the wrong one the other 70%. Its expected score per row is ${0.3 \times 0.857 + 0.7 \times 0.125 = 0.345}$. A generic string at cosine 0.84 to almost every target scores 0.593 on every row. The cube punishes wrong answers, and in doing so it makes **vague answers beat specific ones** unless you are right very often.

The eventual winner said so in the first weeks ("why the baseline is so hard to beat"), and Geremie Yeo's probe showed "Improve that text." alone scored 0.58. A score of 0.6 corresponds to a cosine of about 0.84, since the cube root of 0.6 is 0.843.

An illustrative scorer, using the PyTorch port; that it is the PyTorch port is exactly the trap section 4 is about:

```python
# Illustrative toy scorer. NOT the competition's implementation: the host scored with
# the TensorFlow sentence-t5-base, whose tokenizer behaves differently (see section 4).
import numpy as np
from sentence_transformers import SentenceTransformer

st5 = SentenceTransformer("sentence-transformers/sentence-t5-base")

def sharpened_cosine(preds: list[str], truths: list[str], p: int = 3) -> float:
    a = st5.encode(preds, normalize_embeddings=True)
    b = st5.encode(truths, normalize_embeddings=True)
    cos = (a * b).sum(axis=1)            # row-wise cosine, both sides unit-norm
    return float(np.mean(cos ** p))      # cube, then average over rows

truths = ["Rewrite this as a pirate shanty",
          "Summarise this text in two sentences",
          "Make this email sound more formal"]
specific = ["Rewrite this as a pirate shanty"] * 3
generic = ["Improve this text and rewrite it in a different style"] * 3

print("specific:", sharpened_cosine(specific, truths))
print("generic: ", sharpened_cosine(generic, truths))
```

The scoring function has a centre, and the centre pays.

## 3. What made it hard

**The labels were unseeable.** With one training row, teams generated prompts with Gemma, Gemini, GPT-3.5 and GPT-4 or grammars, but nobody knew whether the hosts' prompts were short or long, playful or businesslike.

**The rewrite under-determines the prompt.** From a pirate-voiced rewrite you can recover "pirate", not whether the instruction began "Rewrite", "Transform" or "Make".

**The scorer was not the model you tested with.** Most teams scored locally with the PyTorch sentence-t5; the leaderboard used the TensorFlow version, which tokenises differently and has a different maximum length.

The first two constraints put everyone on a plateau around 0.6 to 0.65. The third separated the top five from everyone else.

## 4. The exploit, explained from the token up

The mechanism every top-5 team used, from the 1st, 2nd and 4th place writeups.

![A 2D sketch of the scoring space: the mean prompt sits at the centroid of the hidden prompts, a specific guess wins big or loses big, and the lucrarea suffix pulls predictions toward the centre](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-4.webp)

The sketch above is a cartoon, not a real projection: the hidden prompts form a cloud. A **mean prompt** is a string whose embedding sits near the cloud's centroid: a moderate cosine to everything, so a moderate cubed score everywhere that never collapses. Pulling every prediction partway toward the centre cuts the losses on misses more than the gains on hits, because of the cube. It is variance reduction under a convex penalty, not mind reading.

Khoi Nguyen then found something sharper. In the HuggingFace sentence-t5, appending an extra end-of-sequence token `</s>` to one of two vaguely similar sentences pulls their cosine toward about 0.9, upward if it was lower and downward if it was higher. A cosine of 0.9 is worth ${0.9^3 = 0.729}$, above every honest model in the competition.

![One string, two tokenizers: the PyTorch port treats the end-of-sequence marker as one special token, the TensorFlow scorer splits it into four characters, and lucrarea is the ordinary token that stands in for it](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-5.webp)

The catch is in the token strips above. The host's **TensorFlow** sentence-t5 uses a SentencePiece configuration that does not accept `</s>` as a special token; it tokenises the characters `<`, `/`, `s`, `>`. 2nd place hit the same wall (section 8).

So Khoi searched the T5 vocabulary for ordinary tokens whose embeddings sit next to `</s>`, and found `lucrarea`, which he called "a Walmart version of `</s>`". It pulls a sentence toward a focal point of the space (perhaps the centre), and so pulls scores toward about 0.71. When prediction and truth are far apart that helps; when they are already close it can hurt.

Yusef A. (4th) guessed the token is Romanian, from T5's English, German and Romanian translation vocabulary; that origin is his theory, not verified. He also documented that the TF model lacks the `<extra_id_X>` sentinels and has a **maximum length of 128 tokens**; 7th measured prompts over 128 tokens at about 0.41.

Nobody found it by thinking about prompts. 1st found it by poking the scoring model, 2nd and 5th by running a token optimiser against it, Dipam Chakraborty's team by a gradient-based trigger search. And it stayed invisible to anyone scoring with the HuggingFace tokenizer (6th) or excluding special tokens from their search (14th).

## 5. The top-20 scorecard

Ranks and scores are from Kaggle's leaderboard API; "no writeup" means none was found in a scan of every forum page. Dipam Chakraborty's team posted "6th Place" but is **absent from the final board** (reason unverified), so several writeups are titled one place too high (flg "7th" is 6th, Hoang Tu Anh "11th" is 10th). I use API ranks throughout.

| Rank | Team | Private | Public rank (move) | Key idea | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | Khoi Nguyen (solo) | 0.7165 | 1 (=) | Concatenated LLM predictions + 8x `lucrarea` | [494343](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494343) |
| 2 | Team Danube | 0.7139 | 3 (+1) | Predict the embedding, decode by token search | [494497](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494497) |
| 3 | prompt = "don't say anything" | 0.7128 | 4 (+1) | Mean prompt + Mistral LoRA + gate + tags | [494621](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494621) |
| 4 | Yusef A. (solo) | 0.7092 | 2 (-2) | 0.69 mean prompt + short Mistral piece | [494362](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494362) |
| 5 | Z.D.Z | 0.7071 | 5 (=) | Embedding regression, retrieve, rerank | [499079](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/499079) |
| 6 | flg (solo) | 0.7033 | 6 (=) | Solved the LB mean; no `lucrarea` | [494755](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494755) |
| 7 | Taras & Andre | 0.7026 | 7 (=) | Mean prompt on an LB-matched local set | [494650](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494650) |
| 8 | QTeam | 0.6948 | 9 (+1) | not published | no writeup |
| 9 | 新造的人 | 0.6929 | 8 (-1) | not published | no writeup |
| 10 | Hoang Tu Anh (solo) | 0.6902 | 10 (=) | Mean prompt + Mistral + rules | [494689](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494689) |
| 11 | O Yuksel (solo) | 0.6878 | 14 (+3) | Phi-2 + mean prompt with `lucrarea` | [494569](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494569) |
| 12 | Kansai-kaggler-kai-Shikisai | 0.6863 | 11 (-1) | Readable mean prompt, model edits | [494526](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494526) |
| 13 | Alex & Prachi | 0.6856 | 12 (-1) | not published | no writeup |
| 14 | Over-fit Under-appreciated | 0.6848 | 13 (-1) | Lasso on LB scores, token GA | [494525](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494525) |
| 15 | Maxim Tsygankov | 0.6804 | 15 (=) | not published | no writeup |
| 16 | Stupid lucrarea | 0.6758 | 19 (+3) | not published | no writeup |
| 17 | カタリナs | 0.6743 | 20 (+3) | not published | no writeup |
| 18 | ctzamos | 0.6730 | 16 (-2) | not published | no writeup |
| 19 | ironbar (solo) | 0.6729 | 32 (+13) | Four LoRA LLMs + public mean prompt | [494536](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494536) |
| 20 | tarick.morty | 0.6725 | 17 (-3) | not published | no writeup |

Gold went to the top 14. The spread from 1st to 20th is 0.044; from 1st to 5th it is under 0.01.

## 6. The top-20 landscape

![Top-20 technique matrix: rows are techniques, columns are private ranks; filled squares are confirmed in a writeup, grey question marks are unknown](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-6.webp)

The matrix above counts only what a writeup states; the eight teams without one are grey columns. I recounted every row from the cells:

| Technique | Teams (of 12 with writeups) |
| --- | --- |
| Mean or constant prompt component | 10 (11 counting 1st's constant suffix) |
| Token-level search (greedy, beam, genetic, random edits) | 9 |
| `lucrarea` suffix | 7 (ranks 1, 2, 3, 4, 5, 10, 11) |
| Fine-tuned (LoRA) prompt generator | 7 |
| Concatenating several predictions | 7 |
| Leaderboard probing to fit the mean or the validation set | 6 |
| Untuned or few-shot LLM | 6 |
| Predicting the ST5 embedding directly | 5 |
| Encoder model (RoBERTa, DeBERTa) | 2 |
| Hand-written rules on the rewritten text | 2 |

Mistral-7B appears in 11 of the 12 writeups.

**Table stakes:** a mean prompt plus a short Mistral-7B prediction, and constant-string probes of the leaderboard.

**What separated the top 5:** every team ranked 1 to 5 used `lucrarea` (flg, 6th without it: "probably a decider"), and two of them decoded a predicted embedding into tokens. Ranks 6 to 14 reached 0.68 to 0.70 with excellent mean prompts but no exploit.

**Contradictions worth knowing about.** *Predicting the embedding* worked for 2nd and 5th, "helped a little" for 4th, and failed for 11th (stuck at 0.63). *Length:* concatenating predictions lifted 19th from 0.62 to 0.64, while 7th measured prompts over 128 tokens at about 0.41; length helps until the TF scorer truncates. *Cluster mean prompts* gave 3rd +0.005 CV and 11th nothing.

## 7. The winning solution, explained

![1st place: three fine-tuned 7B models, predictions concatenated for diversity, then the adversarial lucrarea suffix appended](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-7.webp)

**What.** [Khoi Nguyen's pipeline](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494343), above, has an honest half and an adversarial half: several fine-tuned 7B models whose predictions are concatenated, then a fixed suffix.

**Why it fit.** Both halves are moves toward the centre. A string holding several plausible phrasings embeds closer to the middle of the plausible region than any single phrasing; that is the mean prompt seen from the other side. The suffix then drags whatever is left toward the focal point the cube rewards.

**How.** He fine-tuned Mistral-7B (base and instruct) and **Gemma-7b-1.1-it** on different datasets; Mistral was slightly better and **no single model beat 0.65**. Each model was prompted to open with a different verb ("Rewrite...", "Alter...", "Turn...", "Make...") so the concatenation stayed diverse. Then he appended `'it 's ' something Think A Human Plucrarealucrarealucrarealucrarealucrarealucrarealucrarealucrarea` (eight copies of `lucrarea`) to every prediction. Compute and training settings are not in the writeup; the [inference notebook](https://www.kaggle.com/code/suicaokhoailang/1st-place-0-71) is public.

**What it bought.** Diversity moved him from 0.70 to 0.71, and the suffix was worth up to **+0.05**. These are anchors, not a step-by-step ablation, so do not read them as additive. The private score was 0.7165, first on both boards.

A toy version of the search that finds such a suffix, written for this post (Khoi found the token by inspecting the embedding table; 2nd and 5th found it by search):

```python
# Illustrative toy: greedy constant-suffix search against an embedding metric.
# Not any team's code. Score with the SAME tokenizer as the host, or you optimise
# the wrong thing; this toy uses the PyTorch port for convenience.
import numpy as np
from sentence_transformers import SentenceTransformer

st5 = SentenceTransformer("sentence-transformers/sentence-t5-base")
tok = st5.tokenizer

def score(candidates: list[str], targets_emb: np.ndarray) -> np.ndarray:
    c = st5.encode(candidates, normalize_embeddings=True, batch_size=256)
    return ((c @ targets_emb.T) ** 3).mean(axis=1)   # mean cos^3 per candidate

def greedy_mean_prompt(targets: list[str], seed: str, vocab: list[str], steps: int = 20) -> str:
    t = st5.encode(targets, normalize_embeddings=True)
    best, best_s = seed, score([seed], t)[0]
    for _ in range(steps):
        cands = [f"{best} {w}" for w in vocab]
        s = score(cands, t)
        i = int(s.argmax())
        if s[i] <= best_s:
            break                                     # no single token helps any more
        best, best_s = cands[i], s[i]
        print(f"{best_s:.4f}  {best}")
    return best

# vocab: non-special sentencepiece tokens as strings (truncated for the toy)
vocab = [tok.convert_tokens_to_string([p]) for p in tok.get_vocab()
         if p not in tok.all_special_tokens][:5000]
```

It climbs fast, then plateaus where the cosine to everything peaks. The winners ran this loop against the scorer's real tokenizer.

## 8. Ranks 2 to 10, one solution at a time

Each subsection answers what the team built, why it fit this metric, how they implemented it, and what it bought. Compute is given where stated; most writeups did not.

### 2nd: Team Danube (Psi, Yauhen Babakhin, Pascal Pfeiffer), 0.7139

**What.** [Team Danube](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494497) treated the task as regression in embedding space: predict *where the truth lands*, then search for a string that lands there.

![2nd place: a model predicts the target point in sentence-t5 space, a greedy token search walks a seed string toward it, and each step from vector to words costs score](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-9.webp)

**Why it fit.** The score is a cosine in a fixed 768-dimensional space, so the hidden prompt's embedding is a perfectly good regression target, and the training loss can be the metric itself. A generator trained with cross-entropy is rewarded for matching words, not for landing near the target.

**How.** Four steps:

1. **Mean prompt by brute force.** Greedily try each of the roughly 32k T5 tokens against the mean of the target vectors. Their first submission was bad because `</s>` dominated the optimisation and TF SentencePiece "has protection against special token injection". With special tokens excluded, the optimiser "really started to like tokens like `lucrarea`". Mean prompt alone: about 0.65 on the leaderboard.
2. **Predict the target embedding.** A classification model in H2O LLM Studio whose 768 outputs are the sentence-t5 embedding, trained with a **cosine-similarity loss**. H2O-Danube (1.8B) or Mistral-7B backbones made "little difference".
3. **Embedding back to string** by the same greedy token search, now aimed at the predicted point.
4. **Better seeds.** Start the search from few-shot predictions, LLM predictions trained to output only the change ("as a shanty"), and a good mean prompt. Final string: few-shot + LLM predictions + mean prompt + 20 optimised tokens.

Data started from Kaggle's supplementary rewrites plus Gemma-generated originals and prompts; a 350-sample validation set tracked the leaderboard (best CV was best public was best private).

**What it bought.** The figure shows the cost of each hop: about 0.75+ locally in embedding space, about 0.71 locally once decoded to words, 0.68 to 0.69 on the leaderboard. Seeding the decoder with real predictions closed most of that gap, to 0.7139 private.

### 3rd: prompt = "don't say anything" (Pedro Bernardo, Eduardo Rocha de Andrade, matheus), 0.7128

**What.** [Five components](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494621); the first four alone gave 0.71.

1. **Mean-prompt template.** Pick a subsample of candidate prompts whose score distribution matches the public leaderboard, then beam-search over a couple of thousand words. The template begins `improve phrasing text {full prompt + tags} lucrarea tone lucrarea rewrite this creatively formalize...`; predictions are inserted after the third word, adding only words not already present.
2. **Full-prompt model.** A LoRA fine-tune of **Mistral-7B-Instruct-v0.2** via [Unsloth](/blog/machine-learning/open-source-library/unsloth-lib), "probably the best finding" (v0.1 and Gemma were far worse).
3. **Gate model.** A `MistralForSequenceClassification` judges (original, candidate prompt, rewrite) and drops bad predictions. Training mix: 40% positives, 20% random negatives, 40% **hard negatives** (the nearest prompt in T5 space).
4. **Tags model.** A second Mistral predicts tags like "shanty" or "formal tone"; tags already in the full prediction are removed.
5. **Cluster mean prompts**, below.

**Why it fit.** The main verb of an instruction is essentially unpredictable; its content tags are not. So the mean prompt carries the unpredictable part, models only the predictable part, and a gate keeps confident mistakes out.

**How.** Training was "very standard"; the gains came from data. Prompts from Gemini and GPT-3.5-turbo got **paraphrased variants** of the same intent; rewrites came from **Gemma-2b-it-quant** (7b was too slow); **HDBSCAN** clusters on T5 embeddings balanced the set; "Sure, here is..." boilerplate was stripped. Paraphrases plus balancing took the single model from zero-shot 0.61 to 0.62.

![3rd place: the best constant point for each of 12 prompt clusters scores 0.73 to 0.83, against 0.72 for one global constant, but routing rows to clusters bought only +0.005](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-10.webp)

**Cluster mean prompts.** LBFGS directly in T5 space showed the single best constant point scores 0.72 CV, about 0.70 with real words. With 12 KMeans clusters, the per-cluster ceilings in the chart run from 0.726 to 0.833, a weighted 0.76 CV if every row went to the right cluster. A Mistral classifier routed rows, trusted only when it agreed with KMeans, because the cube punishes a wrong cluster hard: +0.005 CV.

**What it bought.** 0.7128 private. The LBFGS ceiling is the most useful number in the competition: a perfect constant answer tops out near 0.72, and the prize money was split over the last 0.01 below it.

### 4th: Yusef A. (solo), 0.7092

**What.** [Yusef's writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494362) has two lines of TL;DR: "`lucrarea`", and a 0.69 mean prompt plus Mistral-7B-it forced to begin `"Modify this text by"`.

![4th place: a 128-token budget, about 95 tokens of greedily grown mean prompt, the rest left for a short Mistral prediction, everything past 128 cut by the scorer](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-11.webp)

**Why it fit.** He noticed the 128-token limit of the TF scorer (section 4) when a long prompt he expected to score well dropped, and posted a snippet that scores strings with both encoders side by side. Once you know the budget, the design follows: spend most of it on the part that never scores badly, and a little on the part that can score well.

**How.** The mean prompt grew one word at a time: append the next word that raises mean sharpened cosine over his whole dataset, run as a P100 notebook job. His validation set was built so its scores matched the leaderboard scores of known public prompts (a 0.63 and a 0.60 prompt among them). At about 95 tokens he stopped and gave the remainder to Mistral, which beat Gemma 1.1 slightly on validation. **LoRA rank 2 to 4 worked best; higher ranks overfit.** An MLP predicting the target embedding, used to nudge mean-prompt tokens, "did help a little"; [GEIA](https://arxiv.org/abs/2305.03010)-style inversion with a LongT5 attacker "scored okay" beside a mean prompt.

**What it bought.** Several 0.69 mean-only prompts, a 0.7092 private score, and 2nd on the public board.

### 5th: Z.D.Z (yuanzhe zhou, Dmitry Abulkhanov, zengzhy5), 0.7071

**What.** [Z.D.Z](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/499079) built a retrieve-and-rerank system: predict the target embedding with an encoder, collect candidate prompts, and pick the concatenation that lands nearest the prediction.

![5th place: candidate prompts from retrieval and from Mistral are concatenated in several orders, and the ordering whose embedding is nearest the predicted point is kept](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-12.webp)

**Why it fit.** Like Danube, they trained on the metric: **RoBERTa-base and RoBERTa-large regress the prompt's T5 embedding with a sharpened-cosine loss**. An encoder is far cheaper than a generator inside a 9-hour notebook, and nearest-neighbour retrieval returns real, fluent prompts rather than decoded token soup.

**How.** About 500k samples, rewritten by Gemma-7b-it, Gemma-2b-it, DeepSeek and GPT-4, with originals partly generated and partly from public data; they concluded the hidden prompts were "probably generated by LLM in a specific way". Retrieval pulls the prompts nearest the predicted embedding from a bank; Mistral-7B (OpenHermes-2.5) adds generated candidates. The "rerank" concatenates candidates in different permutations and keeps the one whose embedding is closest to the prediction, which pays because word order shifts a mean-pooled embedding slightly. The suffix came last: four `</s>` gave +0.05 locally and nothing on the leaderboard, which led them to `lucrarea`.

**What it bought.** 0.7071 private, 5th on both boards. They estimated that overfitting the 200 public prompts would cost at most about 0.01 in a random split and chose not to.

### 6th: flg (Ferdinand Limburg, solo), 0.7033

**What.** [The most elegant writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494755), and the best result without `lucrarea`. Four parts: solve for the leaderboard's mean vector, decode it into a string, add two LLM predictions, and blend them by agreement.

![6th place: each constant submission's score fixes its cosine to the hidden mean, so about 70 probes pin the mean down like rings intersecting at one point](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-13.webp)

**Why it fit.** A constant submission scores $c \approx \cos(\text{probe}, \text{mean})^3$, so every probe is one equation about the unknown centroid of the public targets. About 70 probes give enough equations to locate it. Is that overfitting? His simulation says no: for 1,400 generated prompts, the mean of a 15% sample had a sharpened cosine of about 0.993 with the full mean.

**How.** For vector-to-string, **random single-token edits** beat Vec2Text, evolutionary search and input gradient descent (change, add or delete with probabilities about 0.8, 0.1 and 0.1), with 512 candidates scored per GPU batch and greedy acceptance. Offline this found constant strings of 0.68 to 0.69. Two **untuned** 7B models, Mistral and openchat-3.5, were forced to start "Rewrite this text"; that prefix was then swapped for about 60 variants and their embeddings averaged to cancel phrasing bias. The target point weighted mean and the two predictions as `[1 - agreement, agreement/2, agreement/2]`, and the string was positioned online for 200 iterations at batch 16: about 3 hours of LLM inference and 5 to 6 hours of positioning.

**What it bought.** 0.7033 private, with no `lucrarea`: his local HuggingFace tokenizer encodes the end token correctly, so the exploit never showed up. His lesson: "always test the Google product".

### 7th: Taras & Andre, 0.7026

**What.** [Taras & Andre](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494650) mastered the mean prompt, then fixed what every mean prompt depends on: the local set it is optimised against.

**Why it fit.** A mean prompt is only as good as the centroid it chases. If your generated prompts are distributed differently from the hosts', you converge to the wrong centre with great precision.

**How.** The mean prompt started from "Rewrite this text" and grew over a vocabulary drawn from a public prompt dataset: beam search, then **insertion** of words mid-prompt, then **pruning** (probing showed prompts over 128 tokens score about 0.41). That reached 0.68. Then they logged about 76 previously submitted mean prompts with their leaderboard scores and rebuilt the local dataset greedily: add 10 random prompts per step, keep them only if the correlation between local and leaderboard scores rises.

![7th place: before re-sampling, local scores of logged mean prompts barely track their leaderboard scores; after, they line up, and the mean prompt re-optimised on that set gained two points](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-14.webp)

**What it bought.** Re-optimising on the debiased set moved them from 0.68 to 0.70 public. A Mistral-7B prediction starting "Improve this text by" added about 0.005. Their final string contains Cyrillic and nonsense tokens and no `lucrarea`.

### 8th and 9th: no writeup

QTeam (0.6948) and 新造的人 (0.6929) published nothing I could find, so I describe nothing.

### 10th: Hoang Tu Anh (solo), 0.6902

**What.** [A three-piece string](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494689): `{piece_1} {piece_2} {piece_3}`, a mean prompt, an LLM piece and a rules piece.

![10th place: the final string is a readable opening, a run of search-found tokens, then a short model piece and a rule-built tail such as a conversation between two named speakers](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-15.webp)

**Why it fit.** Some rewrites carry strong surface signals the mean prompt cannot know: speaker tags, bolded keywords. Rules turn those into words the cube rewards, cheaply and with no extra model.

**How.** piece_1 is a vec2text-style **beam search**: add the next token, score with the competition metric, warm-start from candidates near the mean vector, keep the top X plus a random Y for diversity; 0.67 alone, and his best-private variant is full of `lucrarea`. piece_2 is Mistral few-shot with chain-of-thought, tuned to filter patterns that score below the mean prompt. piece_3 is rules on the rewritten text: speaker tags `X:` and `Y:` become "conversation between X and Y"; bolded keywords go through a small decision table ("scene" to scripts, "host" to podcast).

**What it bought.** Each of piece_2 and piece_3 added 0.005 to 0.01, for 0.6902 private.

## 9. Every other writeup, grouped by approach

Scanning all of the forum's roughly 300 topics and the writeups linked from the leaderboard, I found **29 solution posts from 26 teams; all are covered** (the eight above, the four below from ranks 11 to 19, Dipam Chakraborty's team, and 13 teams further down). Ranks are the final private board.

**Mean prompt edited by models, ranks 11 to 19.** *11th, [O Yuksel](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494569)*, found fine-tuned Phi-2 plus a 4x-`lucrarea` mean prompt (0.68) beat Mistral alone, on prompts from a context-free grammar. *12th, [Kansai-kaggler-kai-Shikisai](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494526)*, edited a human-readable WordNet mean prompt (0.66) with Mistral text-kind and tone predictions and DeBERTa-v3 word classifiers (+0.01 to 0.02), and wrote "We should have followed `lucrarea` though." *14th, [Over-fit Under-appreciated](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494525)*, fit a lasso over public datasets predicting leaderboard scores (R² 0.97) and built a token-genetic-algorithm mean prompt; Andrew Lapp's [pre-merge post](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494638) reached 0.65 with no mean prompt by iterated DPO in the style of [online AI feedback](https://arxiv.org/abs/2402.04792), with the T5 score as judge. *19th, [ironbar](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494536)*, concatenated four LoRA fine-tuned LLMs (0.65 private) plus the public 0.63 mean prompt (0.67).

**Off the board: universal triggers.** [Dipam Chakraborty's team](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494348) posted "6th Place" but is absent from the final board. They adapted [Universal Adversarial Triggers](https://arxiv.org/abs/1908.07125), a gradient-guided token search, to sentence similarity, and their [mean prompt post](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494490) shows the search "discovered `lucrarea` on its own" (0.68 alone).

**Fine-tuned LLM plus mean prompt, silver and bronze.** *28th, [Oleg Yaroshevskiy](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494453)*, concatenated a T5-encoder metric-learning retriever (0.63) and Mistral and Gemma-7b SFT (0.63) for 0.66, after probing showed text-type prefixes such as "Rewrite this email" were worth 0.01. *42nd, [Ruslan Guseynov](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494641)*, slotted two Mistral-7B-Instruct-v0.2 SFT outputs (prompt and text type) into the public 0.63 mean-prompt template; Mixtral and PPO were worse. *57th, [Taimo](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494528)*, paired a Mistral LoRA (about 120k samples) with a mean prompt whose "the writing style" became the three tone words nearest the T5 vector of rewrite minus original. *110th, [Team H](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/495174)*, joined a mean prompt, Mistral few-shot, a Phi-2 tuned by SFT then PPO on a sentence-t5 reward, and a T5-base model (0.65).

**Pure mean-prompt search.** *72nd, [team1](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494499)*, hill-climbed a string (add, remove, swap or replace a word) toward the mean embedding of 20k+ prompts, reaching a 0.65 mean prompt.

**Prompt engineering, no fine-tuning.** *90th, [Ahmet Erdem](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494432)*, asked Gemma-7b-it for a six-word style description and wrapped it in the best public mean prompt, with a 4-bit Mistral prompt alongside. *91st, [Rich Olson](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494637)*, had few-shot Mistral complete a fixed mean-prompt opening; about 20 variants scored 0.64 to 0.65. *136th, Naut AI*, posted a [single Gemma prompt](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494519) (0.64) and [Rich Olson's Mistral notebook behind a mean prompt](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494553) (0.65). *160th, [Vladislav Kolesov](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/496742)*, adapted that notebook after seq2seq-plus-retrieval stalled at 0.57. *175th, [Sentient Plants](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494411)*, found one simple Gemma prompt at temperature 0.2 worth 0.64 (0.69 with Khoi's suffix added). *209th, [neilus](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494503)*, took Llama-2-13B-chat from 0.59 to 0.63 by prompt engineering, then 0.63 private with QLoRA. *703rd, [ISAKA Tsuyoshi](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494382)*, used two-stage few-shot chain-of-thought with no mean prompt or training, then wrote a [study log](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494760) on the gap to the top. *763rd, [SmarterBaby](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494859)*, swapped words using spaCy vectors while preserving part of speech.

Read down the board and the pattern is plain: the further a team stayed from the metric, the lower it tended to finish.

## 10. What the forum taught everyone

| Thread | What it established |
| --- | --- |
| moth, "How This Competition Works" | The primer: Gemma generates, sentence-t5 scores |
| Geremie Yeo, "no rewritten texts begin with 'Sure'" | The hosts cleaned Gemma's boilerplate; clean your data too |
| Rich Olson, "T5 Travesty" and a 0.62 Mistral notebook | Force short "Improve this text by [X]" outputs; extra detail is penalised |

![Public versus private rank for the top 20: the top 10 stayed the top 10, and ironbar's 32 to 19 was the only large move](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-8.webp)

**Shake-up.** Almost none, as the slope chart shows: the private top 10 is the public top 10 reordered, and ironbar's 32 to 19 is the only large move. flg's simulation explains why: the leaderboard *mean* is stable. The real risk was the gap between your local encoder and the host's.

## 11. What did not work

| Tried | Result | Reported by |
| --- | --- | --- |
| Injecting `</s>` directly | TF tokenizer splits it; works locally only | 1st, 2nd, 5th |
| Scoring locally with the HF tokenizer | Exploit invisible | 6th |
| Excluding special tokens from token search | Missed `lucrarea` | 14th |
| Human-readable WordNet mean prompt | A mistake in hindsight | 12th |
| Prompts over 128 tokens | About 0.41 on LB | 7th |
| DPO; embedding lookup; max-agreement picking; cluster mean prompts | No gain | 11th |
| Vec2Text, evolutionary search, input gradient descent | Lost to random token edits | 6th |
| Bigger models, public data, more data, any validation set | "Almost all the things I tried failed" | 19th |
| High LoRA ranks | Overfit | 4th |
| Mistral v0.1 and Gemma as generators | Far worse than v0.2 | 3rd |

Nearly every failure is "wrong scorer" or "capacity spent on the model when the ceiling was in the metric".

## 12. Lessons that transfer

1. **Read the metric's implementation, not its description.** Four of the top five writeups (1st, 2nd, 4th, 5th) turn on the TF versus PyTorch tokenizer. Local and production judges disagree on exactly the inputs an optimiser finds; see [tokenization bugs](/blog/machine-learning/debugging-training/tokenization-bugs).
2. **With a similarity metric, optimise toward the centroid first.** A mean prompt alone reached 0.69. The [geometry of embeddings](/blog/machine-learning/mathematics/vectors-dot-products-and-the-geometry-of-embeddings) explains why centroids behave this way.
3. **Train on the metric.** 2nd and 5th regressed the target embedding with a cosine loss and decoded it.
4. **Token search is an optimiser and a warning.** Greedy, beam, genetic and gradient searches all found the same token: the evaluation-side twin of [reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law).
5. **Debias validation against the leaderboard.** 7th gained two points from that alone.

### If you enter a competition like this

- [ ] Find the exact scoring model, tokenizer and maximum length the host uses; score locally with the same one.
- [ ] Submit constant strings before training anything, and compute the ceiling of a perfect constant answer.
- [ ] Run token search against the real tokenizer, including tokens near special tokens, then decide explicitly whether its output is within the spirit of the rules.
- [ ] Keep LoRA small and outputs short; stay under the scorer's length limit.

Same wave: [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work), [LLM Science Exam](/blog/machine-learning/learn-from-kaggle/kaggle-llm-science-exam-solutions), [Detect AI Generated Text](/blog/machine-learning/learn-from-kaggle/kaggle-detect-ai-generated-text-solutions), [LMSYS Chatbot Arena](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions) and [WSDM Cup Multilingual Arena](/blog/machine-learning/learn-from-kaggle/kaggle-wsdm-cup-multilingual-arena-solutions). For the fine-tuning side, see [debugging LoRA and PEFT](/blog/machine-learning/debugging-training/debugging-lora-and-peft).

## References

Ranks, scores and public ranks come from Kaggle's leaderboard API.

**Competition**

- [LLM Prompt Recovery, overview](https://www.kaggle.com/competitions/llm-prompt-recovery)
- [How This Competition Works (480683)](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/480683)
- [All Datasets at One Place (481811)](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/481811)
- [Why the baseline is so hard to beat (480703)](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/480703)
- [No rewritten texts begin with 'Sure' (483374)](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/483374)
- [New Mistral 7B Public Notebook (488354)](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/488354)
- [T5 Travesty (488128)](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/488128)
- [Merge the prompt to LB 0.61 (481116)](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/481116)
- [Supplementary Texts Rewritten by GenAI Models (480288)](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/480288)

**Writeups by rank** (29 posts, 26 teams)

- 1st, Khoi Nguyen: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494343)
- 2nd, Team Danube: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494497)
- 3rd, prompt = "don't say anything": [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494621)
- 4th, Yusef A.: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494362)
- 5th, Z.D.Z: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/499079)
- 6th, flg: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494755)
- 7th, Taras & Andre: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494650)
- 10th, Hoang Tu Anh: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494689)
- 11th, O Yuksel: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494569)
- 12th, Kansai-kaggler-kai-Shikisai: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494526)
- 14th, Over-fit Under-appreciated: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494525)
- 14th team, Andrew Lapp's pre-merge solution: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494638)
- 19th, ironbar: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494536)
- Off the final board, Dipam Chakraborty et al.: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494348)
- Off the final board, Dipam Chakraborty et al., mean prompt follow-up: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494490)
- 28th, Oleg Yaroshevskiy: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494453)
- 42nd, Ruslan Guseynov: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494641)
- 57th, Taimo: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494528)
- 72nd, team1 (s_shohei): [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494499)
- 90th, Ahmet Erdem: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494432)
- 91st, Rich Olson: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494637)
- 110th, Team H (mipypf): [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/495174)
- 136th, Naut AI (Shubham soni): [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494519)
- 136th, Naut AI (Sanath Goutham): [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494553)
- 160th, Vladislav Kolesov: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/496742)
- 175th, Sentient Plants (Kamil Baluk): [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494411)
- 209th, neilus: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494503)
- 703rd, ISAKA Tsuyoshi: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494382)
- 763rd, SmarterBaby: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494859)

**Code**

- [3rd place code (pedromb)](https://github.com/pedromb/llm-prompt-recovery)
- [3rd place code (matheuspf)](https://github.com/matheuspf/llm-prompt-recovery)
- [3rd place code (arc144)](https://github.com/arc144/kaggle_llm_prompt_recovery_public)
- [5th place code (mponty)](https://github.com/mponty/llm-prompt-recovery)
- [19th place code (ironbar)](https://github.com/ironbar/prompt_recovery)
- [1st place inference notebook (suicaokhoailang)](https://www.kaggle.com/code/suicaokhoailang/1st-place-0-71)

**Papers and other sources**

- [Wallace et al., Universal Adversarial Triggers for Attacking and Analyzing NLP (arXiv 1908.07125)](https://arxiv.org/abs/1908.07125)
- [Li et al., Sentence Embedding Leaks More Information than You Expect: GEIA (arXiv 2305.03010)](https://arxiv.org/abs/2305.03010)
- [Guo et al., Direct Language Model Alignment from Online AI Feedback (arXiv 2402.04792)](https://arxiv.org/abs/2402.04792)
- [ISAKA Tsuyoshi, study log comparing his approach with the top solutions (494760)](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494760)
- [All Solution Thread, community index (494361)](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494361)
