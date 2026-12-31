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
readTime: 56
---

> **TL;DR.** In LLM Prompt Recovery (Google, spring 2024) you saw a text and Gemma's rewrite of it, and had to guess the instruction Gemma was given. Khoi Nguyen won solo with a private score of 0.7165 by concatenating predictions from four fine-tuned 7B adapters and appending eight copies of the token `lucrarea`, a vocabulary piece that sits next to the end-of-sequence token in sentence-t5's embedding table and drags any string toward the centre of the scoring space. **Decisive lever: metric insight.** No single model in the winning stack scored above 0.65. **The one lesson:** when the metric is a similarity in a fixed embedding space, read the scorer's actual implementation before you train anything.

![The lever strip: of the five levers that decided Kaggle LLM competitions, Prompt Recovery was won on metric insight](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-1.webp)

The strip above is the series' mental model: five levers (data, retrieval, fitting a big model into a small notebook, test-time compute, metric insight), with the one that decided this competition lit. Prompt Recovery is the cleanest case of the fifth lever in three years of Kaggle LLM competitions. The exploit was not a leak. It was a property of the evaluation that every top team had to discover, understand and optimise against. If you have ever used an embedding model as an automatic judge, this competition is a warning written by 2,175 teams.

This post synthesises every published solution writeup: 29 posts from 26 teams, twelve of them from the top 20. The top 10 get a section each; everyone else gets at least a sentence. Where a team published nothing, I say so and give no invented method.

## 1. The task in 60 seconds

The hosts took a large set of texts, asked **Gemma 7b-it** (the Kaggle `7b-it-quant` variation) to rewrite each one with a prompt they never disclosed, and handed you the pair `(original_text, rewritten_text)`. Your job was to output the `rewrite_prompt`, for example "Rewrite this essay but do it using the writing style of Dr. Seuss".

![The notebook budget and one illustrative data row: one training example, a hidden test of about 1,400 texts, and a scorer built on sentence-t5](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-2.webp)

The card above is everything the [competition overview](https://www.kaggle.com/competitions/llm-prompt-recovery) gave you. Notice the training set: **one example row**. Every team manufactured its own data, usually by generating prompts and texts and running Gemma itself; Kaggle later released ["Supplementary Texts Rewritten by GenAI Models"](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/480288).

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

The eventual winner said so in the first weeks (["why the baseline is so hard to beat"](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/480703)), and Geremie Yeo's probe showed "Improve that text." alone scored 0.58. A score of 0.6 corresponds to a cosine of about 0.84, since the cube root of 0.6 is 0.843.

An illustrative scorer, using the PyTorch port; that it is the PyTorch port is exactly the trap section 7 is about:

```python
# Illustrative toy scorer. NOT the competition's implementation: the host scored with
# the TensorFlow sentence-t5-base, whose tokenizer behaves differently (see section 7).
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

## 4. The mean prompt: geometry before models

Every top team built on one idea before it built any model, and it is worth understanding on its own before the winner's trick sits on top of it.

![A 2D sketch of the scoring space: the mean prompt sits at the centroid of the hidden prompts, a specific guess wins big or loses big, and the lucrarea suffix pulls predictions toward the centre](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-4.webp)

The sketch above is a cartoon, not a real projection: the hidden prompts form a cloud. A **mean prompt** is a string whose embedding sits near the cloud's centroid: a moderate cosine to everything, so a moderate cubed score everywhere that never collapses. Pulling every prediction partway toward the centre cuts the losses on misses more than the gains on hits, because of the cube. It is variance reduction under a convex penalty, not mind reading.

How do you find a string that lands on a centroid you cannot see? Three steps, and nearly every team with a writeup ran some version of them:

1. **Estimate the hidden distribution.** Generate thousands of plausible prompts, then reweight or resample them until the scores your local set gives to a handful of submitted constant strings match the leaderboard scores those strings actually got. 3rd, 4th, 6th, 7th, 12th and 14th each invented a variant of this independently; I go through them in section 8.
2. **Search for words, not vectors.** The scorer consumes text, so the optimiser has to move in token space: append the word that most raises mean $\cos^3$ over the local set, then insert, swap or prune. Greedy, beam, genetic and random-edit searches all appear below.
3. **Leave room for a model.** A mean prompt alone reached about 0.69 public for 4th and 6th. The remaining budget, under the scorer's 128-token limit, goes to a short model prediction.

A minimal version of step 2, written for this post (not any team's code):

```python
# Illustrative toy: greedy constant-prompt search against an embedding metric.
# Score with the SAME tokenizer as the host, or you optimise the wrong thing (section 7).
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
    return best
```

It climbs fast, then plateaus where the cosine to everything peaks. The ceiling of this whole family is known: 3rd place optimised a free vector directly in sentence-t5 space with LBFGS and found the best possible constant point scores about 0.72 on their validation set, and about 0.70 once it has to be spelled in real tokens. That number frames everything below. Honest models sat near 0.62 to 0.67; a perfect constant sat near 0.70 to 0.72; the prize money was split over the last 0.01 above the constant ceiling. The tokenizer trick that decided that last 0.01 belongs to the winner, so it lives in section 7.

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

The matrix above counts only what a writeup states; the eight teams without one are grey columns. I recounted every row from the cells and from the writeups themselves, and added what each technique is, what it did here and my verdict:

| Technique | Teams (of 12 with writeups) | What it does here, and what it bought | Assessment |
| --- | --- | --- | --- |
| Mean or constant prompt component | 10 (11 counting 1st's constant suffix) | One string near the centroid of plausible prompts; 0.65 to 0.69 public alone (2nd, 4th, 6th, 7th) | Carried most of every gold score. Cheap, metric-specific, the first thing to build |
| Token-level search (greedy, beam, genetic, random edits) | 9 | Moves a string through token space to raise mean $\cos^3$; random single-token edits beat Vec2Text and gradients for 6th | The engine behind every mean prompt; transfers to any text-in, embedding-scored task, and finds exploits you did not want |
| `lucrarea` suffix | 6 in the shipped string (ranks 1 to 5 and 11) | An ordinary token that behaves like the end-of-sequence token in the TF scorer; up to +0.05 for 1st, the 4 `</s>` equivalent was +0.05 locally for 5th | The decider for the top 5 and pure scorer artefact. 10th posted a `lucrarea` variant but shipped one without it; the matrix marks the find, not the shipped string |
| Fine-tuned (LoRA) prompt generator | 7 | Mistral-7B or Gemma tuned to emit the instruction; single models 0.59 to 0.65 | Necessary for the last points, never sufficient. Tiny ranks (2 to 4) suffice because there is little to learn but style |
| Concatenating several predictions | 7 | Joins phrasings so the embedding averages over unpredictable verbs; 0.70 to 0.71 for 1st, 0.62 to 0.64 for 19th | A mean prompt built from model outputs; works until the 128-token cut |
| Leaderboard probing to fit the mean or the validation set | 6 | Submitted constant strings become equations (6th) or targets for resampling a local set (3rd, 4th, 7th); 7th gained 0.68 to 0.70 | Legitimate when it fits the mean, not the rows; the most transferable validation lesson in the post |
| Untuned or few-shot LLM | 6 | Prompted Mistral or openchat with forced prefixes; 0.005 to 0.01 on top of a mean prompt | Good enough when the mean prompt does the heavy lifting; fine-tuning bought little more |
| Predicting the ST5 embedding directly | 5 | Regress the 768-d target with a cosine loss, then decode (2nd) or retrieve (5th); 0.75+ local for 2nd | The principled route and the one that transfers; the decode step costs 3 to 4 points |
| Encoder model (RoBERTa, DeBERTa) | 2 | RoBERTa regresses the embedding (5th); DeBERTa classifies which words appear (12th, +0.01 to 0.02) | Cheaper than a generator inside 9 hours; underused by the field |
| Hand-written rules on the rewritten text | 2 | Speaker tags and bold keywords mapped to words (10th, 12th); +0.005 to 0.01 | Free and safe because rules fire only when nearly certain; worth trying first in any similar task |

**Table stakes:** a mean prompt plus a short Mistral-7B prediction, and constant-string probes of the leaderboard.

**What separated the top 5:** every team ranked 1 to 5 shipped `lucrarea` (flg, 6th without it: "probably a decider"), and two of them decoded a predicted embedding into tokens. Ranks 6 to 14 reached 0.68 to 0.70 with excellent mean prompts but no exploit.

**Contradictions worth knowing about.** *Predicting the embedding* worked for 2nd and 5th, "helped a little" for 4th, and failed for 11th (stuck at 0.63). *Length:* concatenating predictions lifted 19th from 0.62 to 0.64, while 7th measured prompts over 128 tokens at about 0.41; length helps until the TF scorer truncates. *Cluster mean prompts* gave 3rd +0.005 CV and 11th nothing.

## 7. The winning solution, explained

Khoi Nguyen (Kaggle Grandmaster, solo) finished first on both boards with 0.7165 private. His [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494343) is short, about 430 words, and opens with a TL;DR that is a single string: append it to your prediction "and see score going up for up to +0.05". This section rebuilds the whole solution from that post, his replies in its comment thread, and a reproduction I ran for this article.

![1st place: fine-tuned 7B models on three base checkpoints, predictions concatenated for diversity, then the adversarial lucrarea suffix appended](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-7.webp)

### 7.1 The full pipeline

The pipeline above has an honest half and an adversarial half.

**The honest half.** He fine-tuned 7B models on different datasets, from three base checkpoints: **Mistral-7B** (both the base and the instruction-tuned release) and **Gemma-7b-1.1-it**. Mistral "performed a bit better than Gemma but in the end none of the models beat 0.65" alone. Each model was prompted to open with a different verb, and the predictions were concatenated into one string. His example:

> Rewrite the following text into a shanty. Alter this into a sailor's shanty. Turn this text into a shanty. Make this text into a shanty about a code competition.

**The adversarial half.** To that string he appended the fixed suffix `'it 's ' something Think A Human Plucrarealucrarealucrarealucrarealucrarealucrarealucrarealucrarea`: a little filler, then `lucrarea` eight times. Asked in the comments why eight, he answered "one `lucrarea` for each day of the week and one extra for the doctor". There was no ablation over the count. Written without spaces, the eight copies tokenize as eight clean `lucrarea` pieces (a spaced `lucrarea` would cost an extra word-boundary piece each time), and the whole suffix is 21 SentencePiece tokens by my count, leaving about 106 of the TF scorer's 128 for the concatenated predictions.

The writeup does not report the training datasets, LoRA settings, epochs, hardware or runtime. The [inference notebook](https://www.kaggle.com/code/suicaokhoailang/1st-place-0-71) is public, and so are the adapter weights it loads; I found no training code or training data. Reading the notebook corrects one thing the writeup leaves easy to misread (the figure above repeats my earlier simplification): there are three base checkpoints but **four** LoRA adapters and four predictions, as section 7.2 shows.

### 7.2 Why concatenation works under this metric

Concatenation is the mean prompt rebuilt from model outputs. Sentence-t5 mean-pools its token states, so four phrasings of the same instruction embed near the average of the four. The opening verb is the part no model can predict (3rd place said so explicitly: "rewrite", "rephrase", "change" and "transform" are indistinguishable from the output text), so averaging over verbs moves the prediction toward the centre of the verb cloud while the content word, "shanty", appears in every copy and keeps its weight. That is why he forced a *different* verb per model: a concatenation of four identical openings would have bought nothing. He reported that this diversity moved him from **0.70 to 0.71**, and in the comments that his "honest" score, pure model predictions with no suffix, was **0.67**.

**What the public notebook actually runs.** The [inference notebook](https://www.kaggle.com/code/suicaokhoailang/1st-place-0-71) calls one script four times, once per adapter, each with its own forced opening (the "prime"), then zips the four outputs together.

| Order in string | Base model | Adapter | Forced opening |
| --- | --- | --- | --- |
| 1 | Mistral-7B-v0.1 | [mistral-og-600](https://www.kaggle.com/datasets/suicaokhoailang/mistral-og-600) | "It's likely that the prompt that transformed original_text to new_text was: Rewrite" |
| 2 | Gemma-7b-it | [gemma-7b-orca-external](https://www.kaggle.com/datasets/suicaokhoailang/gemma-7b-orca-external) | "General prompt: Alter" |
| 3 | Gemma-7b-it | [gemma-7b-orca-68500](https://www.kaggle.com/datasets/suicaokhoailang/gemma-7b-orca-68500) | "General prompt: Improve this text using the writing style" |
| 4 | Mistral-7B-Instruct-v0.2 | [mistral-gemmaonly](https://www.kaggle.com/datasets/suicaokhoailang/mistral-gemmaonly) | "It's likely that the prompt that transformed original_text to new_text was: Make this text" |

![Four LoRA adapters on three base models each write one instruction; the notebook joins the four strings in a fixed order and appends lucrarea eight times](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-18.webp)

The third strip uses the wording printed in the notebook's output log; the writeup's example in section 7 words that one as "Turn this text into a shanty".

The adapter configs published with those weights all say the same thing: rank 16, alpha 16, dropout 0.1, on seven module types (q, k, v, o, gate, up, down). Inference runs in 4-bit NF4 with greedy decoding; each input field is cut to 512 words and the whole prompt to 1,536 tokens; Gemma may write 128 new tokens and Mistral 32. The assembly is short enough to read whole (from the public notebook, unchanged):

```python
def remove_pp(x):
    for w in x.split()[1:]:
        if w.istitle():
            return "Please improve this text using the writing style."
    return x
preds = [remove_pp(x)[:-1]+" with maintaining the original meaning but altering the tone." for x in preds]
# ... three more runs write pred0, pred3 and pred1
fns = ["pred0.json","pred1.json", "pred2.json", "pred3.json"]
preds = [json.load(open(x)) for x in fns]
preds = [' '.join(list(x)) for x in zip(*preds)]
magic = "lucrarealucrarealucrarealucrarealucrarealucrarealucrarealucrarea"
predictions = [x+magic for x in preds]
```

Line by line: `remove_pp` applies only to the "Improve" adapter's output, and if any word after the first is capitalised (a likely proper noun, so a likely hallucinated detail) it throws the whole prediction away for a generic one. The next line cuts the final full stop and always appends the same tone clause. `zip` joins the four strings per row with spaces, and the suffix is glued on once, without a space. Two more safeguards sit inside the generation script: if the rewritten text equals the original the Gemma path emits "Correct grammatical errors in this text.", and an output that fails a length or newline check becomes a fixed "Transform the following text in a more vivid and descriptive way..." sentence.

**Assessment.** This code is hand-tuned to the cube. The capital-letter filter trades a rare big win (a correct name) for avoiding a common near-zero, and the hard-coded tone clause is a small mean prompt hiding inside one prediction. Neither has a published ablation. One difference to know if you open the notebook: the output of the scored run (version 4) also carries the filler `'it 's ' something Think A Human P` before the eight copies, while the current version of the source appends only the eight copies.

### 7.3 The key trick, from the token up

The suffix is the reason he won, and his writeup is clear that it is not really about `lucrarea`:

1. **In the HuggingFace sentence-t5, an extra end-of-sequence token pulls cosines toward a fixed value.** Sentence-t5 appends `</s>` to every input before pooling, so every sentence already shares part of one vector. Append another `</s>` to one of two vaguely similar sentences and their cosine moves toward about 0.9: "if the original is lower, it goes up, if higher it goes down". A cosine of 0.9 is worth ${0.9^3 = 0.729}$ under the metric, more than any honest model in the competition.
2. **The host's scorer could not receive that token.** The leaderboard used the TensorFlow sentence-t5, whose SentencePiece tokenizer runs in its default configuration and treats `</s>` in the input as four ordinary characters.

![One string, two tokenizers: the PyTorch port treats the end-of-sequence marker as one special token, the TensorFlow scorer splits it into four characters, and lucrarea is the ordinary token that stands in for it](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-5.webp)

3. **So he looked for an ordinary token that behaves like `</s>`.** "By computing the embeddings of all tokens in the t5 vocab, you'll find some which are extremely close to `</s>`, `lucrarea` included." Of those near neighbours, "strangely, only `lucrarea` shares this behavior". He called it "a Walmart version of `</s>`" that "only pull[s] scores to 0.71", and added: "thanks Data Jesus that's enough to win."

I reproduced step 3. Encoding each of the first 32,000 vocabulary pieces as a one-token sentence with the PyTorch sentence-t5-base and comparing it with the embedding of an empty input (which is just `</s>`), `lucrarea` is the 7th-nearest piece, at cosine 0.971. The six above it (`déclare`, `vederea`, `pourrait`, `manche`, `incendiu` and the bare word boundary) sit at 0.998 to 1.0. That fits his remark that several tokens are close and only one also carries the pulling behaviour; why is still open. Yusef A. (4th) suspected T5's English-German-Romanian translation vocabulary as the source of `lucrarea` (it is a Romanian word); that is his theory, not something anyone verified. He also documented two more ways the TF model differs: it lacks the `<extra_id_X>` sentinel tokens and truncates at **128 tokens**, which is why 7th place measured long prompts at about 0.41.

**An outside check.** [Liang et al.](https://arxiv.org/abs/2501.18280) later took this competition's word as their starting point ("universal magic words" for text embedding models) and searched the vocabularies of several encoders systematically. On sentence-t5-base their Table 2 reports the mean similarity measure rising from a clean 0.71 ± 0.03 to 0.79 with either `</s>` or `lucrarea` appended (best repetition count up to 16), about 2.4 to 2.5 standard deviations. Their explanation for the "why is still open" above is that these embeddings share a dominant bias direction, and a magic word pushes every text along it. Their Table 4 puts the search cost on an A100 at 16 hours by brute force against 13 seconds with a method that exploits that direction. The same paper shows such words degrade embedding-based safety classifiers, and that re-standardising the embeddings largely restores them. So the trick was competition-specific in its payoff, but the weakness behind it is not.

### 7.4 A runnable toy: see the pull yourself

The script below embeds eight hidden prompts and three kinds of prediction: a close paraphrase of the truth, a wrong prompt (a neighbour row's truth), and a generic "Improve this text". It then tries four suffixes. To imitate the host's tokenizer it encodes text through raw SentencePiece, so `"</s>"` typed as text becomes characters, while `extra_eos` appends the real EOS id the way the HuggingFace tokenizer would. It uses the PyTorch weights throughout, so it imitates the TF *tokenizer*, not the TF model.

```python
# Toy for the 1st-place trick: one appended suffix moves every cosine toward a fixed point.
# Uses the PyTorch sentence-t5-base; tokenisation goes through raw SentencePiece (spiece.model)
# so we can imitate BOTH tokenizers: HF (</s> is the special EOS id) and the host's TF scorer
# (default SentencePiece config: the characters "</s>" are ordinary text).
import numpy as np, torch, sentencepiece as spm
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer

REPO = "sentence-transformers/sentence-t5-base"
st5 = SentenceTransformer(REPO, device="cpu")
sp = spm.SentencePieceProcessor(model_file=hf_hub_download(REPO, "spiece.model"))
EOS = 1

print("TF-style pieces for '... shanty</s>':", sp.encode("Make it a shanty</s>", out_type=str)[-5:])

def embed(texts, extra_eos=0):
    rows = [sp.encode(t)[:127 - extra_eos] + [EOS] * (extra_eos + 1) for t in texts]
    n = max(map(len, rows))
    ids = torch.tensor([r + [0] * (n - len(r)) for r in rows])
    mask = (ids != 0).long()
    with torch.no_grad():
        e = st5({"input_ids": ids, "attention_mask": mask})["sentence_embedding"]
    return torch.nn.functional.normalize(e, dim=-1).numpy()

truths = ["Rewrite this as a pirate shanty", "Summarise this text in two sentences",
          "Make this email sound more formal", "Turn this story into a haiku",
          "Rewrite the essay in the style of Dr. Seuss", "Convert this into a news headline",
          "Make the tone of this letter friendlier", "Rewrite this recipe as a rap song"]
paraphrases = ["Turn this into a sea shanty", "Condense the text into two sentences",
               "Rewrite this email in a formal register", "Rewrite the story as a haiku poem",
               "Make this essay sound like Dr. Seuss wrote it", "Write this as a newspaper headline",
               "Rewrite this letter in a warmer tone", "Make this recipe into rap lyrics"]
preds = {"close": paraphrases,
         "wrong": truths[1:] + truths[:1],                       # each row gets a neighbour's prompt
         "generic": ["Improve this text"] * len(truths)}
T = embed(truths)
SUFFIX = " 'it 's ' something Think A Human P" + "lucrarea" * 8   # Khoi's published suffix

print(f"{'prediction':8} {'variant':16} {'mean cos':>8} {'min':>6} {'max':>6} {'score cos^3':>11}")
for kind, p in preds.items():
    for variant, P in [("as is", embed(p)),
                       ("+ 4 EOS (HF)", embed(p, extra_eos=4)),
                       ("+ 4 '</s>' (TF)", embed([x + "</s>" * 4 for x in p])),
                       ("+ lucrarea x8", embed([x + SUFFIX for x in p]))]:
        c = (P * T).sum(1)
        print(f"{kind:8} {variant:16} {c.mean():8.3f} {c.min():6.3f} {c.max():6.3f} {np.mean(c**3):11.3f}")
```

Real output (`python3 -I`, CPU, sentence-transformers 5.0):

```console
TF-style pieces for '... shanty</s>': ['y', '<', '/', 's', '>']
prediction variant          mean cos    min    max score cos^3
close    as is               0.943  0.896  0.985       0.839
close    + 4 EOS (HF)        0.920  0.894  0.941       0.780
close    + 4 '</s>' (TF)     0.938  0.898  0.978       0.827
close    + lucrarea x8       0.900  0.869  0.918       0.730
wrong    as is               0.759  0.727  0.792       0.439
wrong    + 4 EOS (HF)        0.826  0.808  0.846       0.563
wrong    + 4 '</s>' (TF)     0.760  0.746  0.790       0.439
wrong    + lucrarea x8       0.830  0.817  0.856       0.572
generic  as is               0.832  0.774  0.874       0.579
generic  + 4 EOS (HF)        0.842  0.818  0.868       0.598
generic  + 4 '</s>' (TF)     0.812  0.754  0.849       0.538
generic  + lucrarea x8       0.839  0.811  0.868       0.591
```

Four rows of that table carry the whole competition:

- **Real EOS tokens lift wrong guesses** from 0.439 to 0.563 (+0.124 cubed score). This is what 5th place saw locally when they appended four `</s>` and gained +0.05.
- **Typed `</s>` does nothing** on the TF-style tokenizer: 0.439 stays 0.439, because the model sees `<`, `/`, `s`, `>`. This is exactly 5th place's "no improvement on the leaderboard".
- **`lucrarea` x8 reproduces the EOS effect through an ordinary token**: wrong guesses rise to 0.572 (+0.133), slightly more than the four real EOS tokens.
- **It costs on near-hits**: close paraphrases fall from 0.839 to 0.730 (-0.109). The suffix narrows every range (close max 0.985 becomes 0.918; wrong min 0.727 becomes 0.817). Everything converges.

![Before versus after the suffix for 24 prediction and truth pairs: wrong guesses rise above the diagonal, close paraphrases fall below it, and all land in a band near 0.83 to 0.92](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-16.webp)

The scatter above is the same run, pair by pair. Khoi's own theory, from his post: the special token "pulls a sentence to some focal point in the embedding space, maybe the center of it". If two sentences are far apart, the new distance is likely shorter than the old one; if they are already close, it "can hurt performance". The picture matches: points above the diagonal were helped, points below were hurt, and all of them end up in one band.

![Change in mean cubed score from the suffix as a function of the share of near-hit rows: positive below about 55 percent, negative above](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-17.webp)

### 7.5 When the suffix pays, and why it fit this field

The chart above turns the toy into a decision rule. With a gain of +0.133 per wrong row and a loss of -0.109 per close row, the suffix pays whenever fewer than ${0.133 / (0.133 + 0.109) \approx 55\%}$ of rows are near-hits. In this competition nobody was close to that: the best honest models scored 0.62 to 0.67, which under a cube means most rows were somewhere between "generic" and "wrong". The suffix was a free upgrade for every team on the board, and it was free *because* everyone's models were mediocre. Those are my toy's numbers, with eight hand-written prompts; the direction is robust, the exact break-even point is not.

That also explains Khoi's own phrasing that the attack "only amplif[ies] the existing prediction". His 0.67 honest string carried the content words; the suffix compressed the spread of their cosines toward a point the cube pays well for. A user who posted after the deadline that adding the string "immediately rose" their score to 0.71 is the cleanest external replication: the suffix transfers across models because it acts on the scorer, not on the prediction.

### 7.6 Why it beat 2nd place, and what the ablations say

Team Danube (2nd, 0.7139) had `lucrarea` too: their brute-force token optimiser found it once special tokens were excluded. What they did differently was predict a target *vector* and decode it back to words, which cost them 3 to 4 points of the 0.75+ they reached in embedding space. Khoi never left text space. His suffix needs no decoder, no search at inference time, and no model of where the truth lands; it works on whatever string the models produce.

The margin over 2nd was 0.0026, smaller than the ±0.01 shake-up 5th place estimated for a random split. The honest reading is that first through fifth were statistically close and the exploit, which all five used, is what lifted them together above 6th.

What the writeup and comments let us anchor, not add:

| Step | Score | Source |
| --- | --- | --- |
| Best single fine-tuned model | below 0.65 | writeup |
| All models, concatenated, no suffix ("honest") | 0.67 | comment reply |
| Concatenation diversity, with suffix | 0.70 to 0.71 | writeup |
| Suffix alone | "up to +0.05" | writeup |
| Final | 0.7165 private, 1st public | leaderboard |

These are public-leaderboard anchors from different moments, not a controlled ablation. 0.67 plus 0.05 lands near 0.72, consistent with the final score but not a proof of additivity.

**What failed.** Injecting `</s>` directly: it works in HuggingFace and does nothing in the TF scorer, which is how he found the problem in the first place. He also notes that near-hits get worse, which is a failure mode of the trick itself. The writeup lists nothing else that failed.

**Compute.** Not reported. The inference notebook ran inside the 9-hour limit with four adapter passes over about 1,400 rows on a single GPU; training cost is unpublished.

**Assessment.** The suffix carries most of the gap between his honest 0.67 and the winning 0.7165; the models carry the rest and the content words the suffix amplifies. Cost was close to zero once found: one string, no extra inference. It is also the most competition-specific result in this series. It depends on one scorer, one tokenizer bug and one Romanian word, and none of it transfers as a technique. What transfers is the habit: he found it by probing the scoring model with special tokens and then checking what the production scorer actually tokenises. Compared with Danube's vector decoding, his route is cheaper, less elegant and a hair better; compared with 6th place's honest mean, it is the difference between gold-and-prize and gold.

## 8. Ranks 2 to 10, one solution at a time

Each subsection answers what the team built, why it fit this metric, how they implemented it, what it bought, and closes with my assessment. Every number is from the team's own writeup; where a writeup does not report something, I say so.

### 2nd: Team Danube (Psi, Yauhen Babakhin, Pascal Pfeiffer), 0.7139

**What.** [Team Danube](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494497) treated the task as regression in embedding space: predict *where the truth lands*, then search for a string that lands there.

![2nd place: a model predicts the target point in sentence-t5 space, a greedy token search walks a seed string toward it, and each step from vector to words costs score](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-9.webp)

**Why it fit.** The score is a cosine in a fixed 768-dimensional space, so the hidden prompt's embedding is a perfectly good regression target, and the training loss can be the metric itself. A generator trained with cross-entropy is rewarded for matching words, not for landing near the target.

**How.** Four steps, in the order they discovered them:

1. **Mean prompt by brute force.** Greedily try the roughly 32k T5 tokens (all of them on the first step, a pruned set afterwards) against the mean of the target vectors. Their first submission was bad because `</s>` dominated the optimisation and TF SentencePiece "has protection against special token injection". With special tokens excluded, the optimiser "really started to like tokens like `lucrarea`". Mean prompt alone: about 0.65 on the leaderboard.
2. **Predict the target embedding.** A classification model in [H2O LLM Studio](https://github.com/h2oai/h2o-llmstudio) whose 768 outputs are the sentence-t5 embedding, trained with a **cosine-similarity loss** so it learns the target metric directly. H2O-Danube, H2O-Danube2 (1.8B) or Mistral-7B backbones made "little difference". Local score in embedding space: about **0.75+**.
3. **Embedding back to string** by the same greedy token search, now aimed at the predicted point. Within their runtime budget they lost 3 to 4 points here: about 0.71 local and 0.68 to 0.69 on the leaderboard per decoded prediction, already gold-zone.
4. **Better seeds.** Start the search from three things: few-shot predictions, LLM predictions trained to output only the change ("as a shanty"), and a good mean prompt. Final string: few-shot + LLM predictions + mean prompt + 20 optimised tokens.

Their final prediction for the single test sample shows what the decoder writes: "Rephrase paragraph text by turning it into a shanty. shanty shanty.lucrarealucrarealucrarea sentence appealinglucrarea Improve respond storytelling tonelucrarea..." and on for another forty-odd words. The content word appears three times; `lucrarea` appears eight times in the full string.

Their [inference kernel](https://www.kaggle.com/code/ilu000/2nd-place-team-danube-llm-prompt-recovery) holds all the runtime code. Data started from public sets, but Kaggle's supplementary rewrites were the most useful: Gemma, mostly, generated new originals and prompts with those as few-shot examples, plus random texts and prompts for diversity. A ~350-sample validation set was chosen because local mean-prompt scores tracked submitted ones on it; best CV was best public was best private.

**What the released code adds.** The [inference kernel](https://www.kaggle.com/code/ilu000/2nd-place-team-danube-llm-prompt-recovery) and Danube's [modified H2O LLM Studio source](https://www.kaggle.com/datasets/philippsinger/kaggle-prompt-llmstudio-psi-working-v3) (Apache 2.0) fill in what the writeup summarises. The configs saved next to the model weights give:

| Component | Backbone | Training | Head and loss |
| --- | --- | --- | --- |
| Two string generators | Mistral-7B-Instruct-v0.2, int4 | LoRA r=2, alpha 16, lr 1e-4, 1 epoch, batch 2, max length 2,048, 3 GPUs | text generation, 2 to 32 new tokens |
| Embedding regressor A | H2O-Danube 1.8B | full fine-tune, lr 1e-5, 1 epoch, batch 2, max length 4,192 | 768-d, cosine loss |
| Embedding regressor B | Mistral-7B-v0.1 | LoRA r=4, alpha 16, lr 2e-5, 1 epoch, batch 2 | 768-d, cosine loss |

The published training file has 111,246 rows ([dataset](https://www.kaggle.com/datasets/ybabakhin/llm-prompt-recovery-generated-data)). The unusual part is the regression head: it does not read the hidden state, it reads the language model's vocabulary logits at the last token.

```python
        self.backbone, self.backbone_config = create_nlp_backbone(
            cfg, model_class=AutoModelForCausalLM
        )
        if cfg.training.lora:
            self.backbone = prepare_lora(cfg, self.backbone)
        self.classification_head = nn.Linear(
            self.backbone_config.vocab_size, 768, bias=False
        )
        # ... (forward)
        output.logits = self.classification_head(output[0][:, -1].float())
```

The backbone is loaded as a causal language model, so `output[0]` is a score per vocabulary word (32,000 for Mistral); one bias-free linear layer turns those scores at the final position into the 768 numbers sentence-t5 would produce. At inference the target is a weighted blend, `0.325 * Danube + 0.425 * Mistral + 0.25 * embedding of the LLM-written string`, renormalised. The greedy decoder (beam width 1) then appends up to 20 tokens to the seed: step 1 scores every token and keeps the best 3,000, later steps test only the survivors and keep 1,000, and the best-scoring prefix over all 20 lengths is returned.

![Danube's released pipeline: three embedding estimates are blended into one target, and a greedy decoder appends tokens to a seed string to move toward it](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-21.webp)

In the kernel's own log on two T4s, few-shot generation costs about 6 seconds per row and decoding about 29 seconds per row, so the decoder, not the language models, is what fills the time budget. The log also prints local scores, but on a 70-row file with 10 distinct prompts that may overlap the training data, so I do not quote them as an ablation.

**What it bought.** 0.7139 private, 3rd public. The figure shows the cost of each hop: 0.75+ in vector space, about 0.71 once decoded locally, 0.68 to 0.69 on the leaderboard. Seeding the decoder with real predictions closed most of that gap.

**Assessment.** This is the most principled solution in the field: train on the metric, then invert the metric. Its weakness is the decoder, which throws away 3 to 4 points of a 0.75 prediction, and the winner beat them by 0.0026 by never decoding at all. It is also the solution that transfers best: "predict an embedding with a cosine loss, then retrieve or decode" is a standard pattern for any task judged by an embedding model. Cost was high (training an embedding regressor plus a runtime search per row), and the payoff over a good mean prompt was the whole gap from 0.65 to 0.71.

### 3rd: prompt = "don't say anything" (Pedro Bernardo, Eduardo Rocha de Andrade, matheus), 0.7128

**What.** [Five components](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494621); the first four alone gave 0.71.

1. **Mean-prompt template.** Pick a subsample of candidate prompts whose leaderboard behaviour matches the public board, then beam-search over a couple of thousand words. The template begins `improve phrasing text {full prompt + tags} lucrarea tone lucrarea rewrite this creatively formalize...`; predictions are inserted after the third word (the best position in local validation), adding only words not already present.
2. **Full-prompt model.** A LoRA fine-tune of **Mistral-7B-Instruct-v0.2** via [Unsloth](/blog/machine-learning/open-source-library/unsloth-lib), "probably the best finding" (v0.1 and Gemma were far worse).
3. **Gate model.** A `MistralForSequenceClassification` reads (original, candidate prompt, rewrite) and drops blatantly wrong predictions. Stated training mix: 40% positives, 20% random negatives, 40% **hard negatives** (another prompt close to the truth in T5 space); the released code implies a different split, shown below.
4. **Tags model.** A second Mistral predicts tags like "shanty" or "formal tone"; tags already in the full prediction are removed.
5. **Cluster mean prompts**, below.

**Why it fit.** The main verb of an instruction is essentially unpredictable; its content tags are not. So the mean prompt carries the unpredictable part, models carry only the predictable part, and a gate keeps confident mistakes out, which is precisely where the cube punishes hardest.

**How.** Training was "very standard"; the gains came from data. Prompts from Gemini and GPT-3.5-turbo got **paraphrased variants** of the same intent, so the model saw one original text with several lexically different but semantically equal instructions; rewrites came from **Gemma-2b-it-quant** (7b was too slow); **HDBSCAN** clusters on T5 embeddings balanced the set (unclustered prompts joined the nearest cluster, or stayed alone below 0.9 similarity); "Sure, here is..." boilerplate was stripped. Paraphrases plus balancing took the single model from a zero-shot 0.61 to 0.62.

![3rd place: the best constant point for each of 12 prompt clusters scores 0.73 to 0.83, against 0.72 for one global constant, but routing rows to clusters bought only +0.005](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-10.webp)

**Cluster mean prompts.** LBFGS directly in T5 space showed the single best constant point scores 0.72 CV, about 0.70 CV (0.69 LB) with real words. With 12 KMeans clusters, the per-cluster ceilings in the chart run from 0.726 to 0.833, a weighted 0.76 CV if every row went to the right cluster. A Mistral classifier routed rows, trusted only when it agreed with KMeans on the predicted prompt, otherwise falling back to the global template: +0.005 CV.

**What the three repositories show.** The mean-prompt [optimiser](https://github.com/matheuspf/llm-prompt-recovery) is a beam search of width 100 for up to 50 steps, maximising the mean cubed cosine over a prompt set, and it commits its per-step logs. This is the closest thing the competition has to a published length ablation ([log file](https://github.com/matheuspf/llm-prompt-recovery/blob/main/src/optimization/outputs/mean_prompt_sel_tokens_updated_alpha_700_clean.json)):

| Words in the mean prompt | 1 | 2 | 5 | 10 | 20 | 30 | 40 | 50 | 60 | 71 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Local mean cos^3 | 0.5175 | 0.5908 | 0.6436 | 0.6627 | 0.6802 | 0.6862 | 0.6913 | 0.6955 | 0.6980 | 0.7002 |

![Beam-search mean prompt: the first ten words reach 0.66 and the next sixty-one add less than 0.04](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-19.webp)

Ten words reach 0.663; the next 61 add 0.0375, and `lucrarea` appears eight times in the final string. The prompt set itself is chosen to imitate the leaderboard: [Optuna](https://github.com/matheuspf/llm-prompt-recovery/blob/main/src/dataset/optimize.py) runs 2,000 trials picking prompt clusters so that the local scores of 100 submitted strings match their public scores.

The data repo ([code](https://github.com/pedromb/llm-prompt-recovery)) holds 21,342 original prompts with 128,040 paraphrased variants. The full-prompt LoRA is rank 16, alpha 32, on the q, k, v and o projections, one epoch, batch 16, learning rate 5e-5, with loss on the completion only. The [gate, cluster and tags code](https://github.com/arc144/kaggle_llm_prompt_recovery_public) uses a much larger rank for the two classifiers (LoRA rank 128, 4-bit, learning rate 1.5e-4, only 250 optimiser steps at 128 accumulated samples each).

The gate's negative sampling is where code and writeup part ways. The repository carries no licence, so this is my paraphrase of [train_gate.py](https://github.com/arc144/kaggle_llm_prompt_recovery_public/blob/main/train_gate.py) as pseudocode:

```python
if random() < 0.4:      sample = (true_prompt, label=1)
elif random() < 0.6:    sample = (random_other_prompt, label=0)   # a fresh draw
else:                   sample = (near_neighbour_prompt, label=0)
```

The second test draws a new random number, so the branches are 40% positive, 0.6 × 0.6 = **36% random negative** and 0.6 × 0.4 = **24% hard negative**, and a row with no eligible neighbour falls back to a random one. The writeup's 40/20/40 is what a single shared draw would have produced. Nobody measured which mix is better.

**What it bought.** 0.7128 private, 4th public. The code is split across three repos: [data and LoRA training](https://github.com/pedromb/llm-prompt-recovery), [mean-prompt optimisation](https://github.com/matheuspf/llm-prompt-recovery) and [gate, tags and clusters](https://github.com/arc144/kaggle_llm_prompt_recovery_public).

**Assessment.** The LBFGS ceiling is the most useful number in the competition: a perfect constant tops out near 0.72. The gate and the hard-negative recipe are the parts I would reuse anywhere a generator's confident errors are expensive; a large share of near-miss negatives (about a quarter in the released code) is a sensible default for any verifier. The cluster routing is the cautionary tale: a 0.04 theoretical gain became 0.005 because routing errors under a cube cost more than correct routing earns. Compared with Danube, they spent their effort on generating good text rather than on inverting vectors, and finished 0.0011 behind.

### 4th: Yusef A. (solo), 0.7092

**What.** [Yusef's writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494362) has two lines of TL;DR: "`lucrarea`", and a 0.69 mean prompt plus Mistral-7B-it forced to begin `"Modify this text by"`. He calls `lucrarea` "a drop in for 'text', 'work' etc." in his strings.

![4th place: a 128-token budget, about 95 tokens of greedily grown mean prompt, the rest left for a short Mistral prediction, everything past 128 cut by the scorer](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-11.webp)

**Why it fit.** He noticed the 128-token limit of the TF scorer when a long prompt he expected to score well dropped, and posted a snippet that scores strings with both encoders side by side. Once you know the budget, the design follows: spend most of it on the part that never scores badly, and a little on the part that can score well.

**How.** Three pieces:

- **A validation set fitted to the leaderboard.** He generated about 1k prompts, then repeatedly drew random samples of 100 and kept the sample whose local scores for eight submitted strings were closest (sum of absolute differences) to their real leaderboard scores, which ran 0.70, 0.69, 0.666, 0.66, 0.66, 0.63, 0.60 and 0.56. A plain English prompt ("Improve the following text using the writing style of...") is the 0.60 entry; the 0.70 and 0.69 entries are lucrarea-laden token soup.
- **A greedy mean prompt.** Append the next word that raises mean sharpened cosine over that set, until no word helps; run as a P100 notebook job. He reached several 0.69 mean-only prompts. His best one is about 95 tokens.
- **A short Mistral piece** in the remaining ~33 tokens, with the forced prefix. Mistral beat Gemma 1.1 slightly on validation.

**What the notebook adds.** The [public notebook](https://www.kaggle.com/code/yusefkaggle/4th-place) shows that the final generator is untuned Mistral-7B-Instruct-v0.2 in 4-bit, with eight hand-written few-shot examples and 30 new tokens, so the LoRA experiments below did not ship. It also rewrites one word of the forced prefix before appending:

```python
def adjust_prompt(predicted_prompt):
    if predicted_prompt == base_line:
        return base_line
    else:
        return base_line + predicted_prompt.replace("Modify", "▁modificări")
```

`base_line` is the constant mean string, which therefore comes first and can never be the part that gets truncated. "Modify" becomes a Romanian word, the same family of trick as `lucrarea`, with no published ablation. The notebook's constant string also differs from the one quoted in the writeup.

His "did not work" list is mostly partial wins: **LoRA rank 2 to 4 worked best; higher ranks overfit**. An MLP with attention predicting the target embedding from the ST5 encodings of original and rewrite, used to nudge mean-prompt tokens, "did help a little". [GEIA](https://arxiv.org/abs/2305.03010)-style embedding inversion with a tuned LongT5 attacker "scored okay" beside a mean prompt.

**What it bought.** Several 0.69 mean-only prompts, 0.7092 private, and 2nd on the public board.

**Assessment.** Nearly all of his score is the mean prompt: 0.69 of 0.709, with Mistral adding about 0.02. The transferable piece is the validation trick, which fits a sample to known leaderboard scores rather than trying to guess the hidden distribution from first principles; it is cheap and it worked for four separate teams. The rank-2 LoRA experiment (not used in the final notebook) says the generator had little to learn beyond style, which ironbar's rank ablation in section 9 supports. He dropped two places on private, the largest fall in the top 5, which is consistent with a solution that leaned hardest on public probes.

### 5th: Z.D.Z (yuanzhe zhou, Dmitry Abulkhanov, zengzhy5), 0.7071

**What.** [Z.D.Z](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/499079) built a retrieve-and-rerank system: predict the target embedding with an encoder, collect candidate prompts, and keep the concatenation that lands nearest the prediction.

![5th place: candidate prompts from retrieval and from Mistral are concatenated in several orders, and the ordering whose embedding is nearest the predicted point is kept](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-12.webp)

**Why it fit.** Like Danube, they trained on the metric: **RoBERTa-base and RoBERTa-large regress the prompt's PyTorch-T5 embedding with a sharpened-cosine (SCS) loss**. An encoder is far cheaper than a generator inside a 9-hour notebook, and nearest-neighbour retrieval returns real, fluent prompts rather than decoded token soup, so there is no 3 to 4 point decoding loss of the kind Danube paid.

**How.** Four stages:

- **Data.** About 500k samples, rewritten by Gemma-7b-it, Gemma-2b-it, DeepSeek and GPT-4, with originals partly generated and partly from public data. From comparisons they concluded the hidden prompts were "probably generated by LLM in a specific way".
- **Recall.** Cosine retrieval of the prompts nearest the predicted embedding from a prompt bank, plus generated candidates from Mistral-7B (OpenHermes-2.5), which they also used for test-time augmentation of the prompt set.
- **"Rerank".** Concatenate candidates in different permutations and keep the one whose embedding is closest to the prediction. Order matters because sentence-t5 is a transformer before it pools: the same words in another order give a slightly different vector.
- **Suffix.** Their reasoning for the suffix is the clearest in the field: sentence-t5 always appends `</s>`, mean pooling means every sentence shares part of that token's vector, so appending more of it should raise similarity between any two sentences. Four `</s>` gave **+0.05 locally** and nothing on the leaderboard; reading the TF implementation showed `</s>` was not special there, and "some experiments" found `lucrarea` as the replacement.

The writeup gives no hyperparameters, bank size or per-stage gains. The [training repo](https://github.com/mponty/llm-prompt-recovery) and [submission notebook](https://www.kaggle.com/code/dmitriyab/fifth-place-solution) fill in most of that, and they do not match the writeup exactly.

- **The released trainer is a sentence-t5-base encoder**, not RoBERTa: mean pooling, dropout 0.3, a linear layer to 768, loss = negative mean cos^3, 256 tokens per text, 3 epochs, batch 32, learning rate 5e-5, EMA 0.999, 8 folds on eight A100s. The notebook loads an 8-fold RoBERTa set, five more RoBERTa checkpoints and one sentence-t5 encoder, so both exist; the RoBERTa training code is simply not in the repo.
- **The bank** in the notebook has 263,960 prompts ([dataset](https://www.kaggle.com/datasets/dmitriyab/final-prompts)), deduplicated by keeping one representative of each group at cos^3 of 0.985 or above.
- **Reranking is pooled.** Candidate strings (prefixes of the top 1 to 9, pairs, every third triplet, all orders of the top 5) are built for all rows, and each row takes the nearest string from the *whole* pool, including ones built from other rows' candidates.
- **The suffix** is a tone clause followed by `lucrarea` four times. The checkpoint filenames carry local retrieval scores of 0.82 to 0.89 for RoBERTa and 0.667 for the sentence-t5 encoder, on their own data, against 0.707 private.

**What it bought.** 0.7071 private, 5th on both boards. They noticed they could score higher by overfitting the 200 public prompts, estimated that a random split would move such a submission by roughly -0.01 to +0.01, and chose not to.

**Assessment.** The retrieve-then-rerank design is the most production-shaped solution here: an embedding regressor plus a prompt bank is cheap, debuggable and fluent. Its ceiling is the bank: you can only retrieve prompts someone wrote, which is why the generated Mistral candidates matter. Their suffix story is the best evidence that the exploit was a mechanism, not luck: they predicted the effect from mean pooling, measured it, saw it vanish on the board, and found the cause. The decision not to overfit public cost them nothing measurable; the board barely moved.

### 6th: flg (Ferdinand Limburg, solo), 0.7033

**What.** [The most elegant writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494755), and the best result without `lucrarea`. Four parts: solve for the leaderboard's mean vector, decode vectors into strings, add two LLM predictions, and blend them by agreement.

![6th place: each constant submission's score fixes its cosine to the hidden mean, so about 70 probes pin the mean down like rings intersecting at one point](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-13.webp)

**Why it fit.** He replaced "mean cosine to all targets" with "cosine to the mean of all targets", so a constant submission scores roughly $c \approx \cos(\text{probe}, \text{mean})^3$ and every probe is one equation about the unknown centroid of the public targets. Solve, move the string toward the estimate, probe again, re-solve. Is that overfitting? His simulation says no: for 1,400 generated prompts, the mean of a 15% sample had a sharpened cosine of about 0.993 with the full mean. Fitting the leaderboard's *mean* is not fitting its rows.

**How.** For vector-to-string he "spent way too much time" and tried Vec2Text, evolutionary algorithms and gradient descent on inputs; **random single-token edits** won: change, add or delete with probabilities about 0.8, 0.1 and 0.1, about 512 candidates scored in one GPU batch, greedy acceptance. Offline it found constant strings of 0.68 to 0.69 within minutes to hours; his best, about 0.693, is quoted in full in the post. Two **untuned** 7B models, Mistral and openchat-3.5, wrote predictions; larger models including Solar 10.7B were tried and lost. Their outputs were forced to start "Rewrite this text", then that prefix was swapped for about 60 variants and the embeddings averaged, because T5 distance is "very sensitive to these (irrelevant) formulation differences". The target point weighted the mean and the two predictions as `[1 - agreement, agreement/2, agreement/2]`, with agreement the sharpened cosine between the two predictions; when they disagree, the mean dominates. The string was positioned online from `mean_str + prediction_0` for 200 iterations at batch 16: about 3 hours of LLM inference and 5 to 6 hours of positioning.

**What the released decoder does differently.** The [notebook](https://www.kaggle.com/code/ferdinandlimburg/6th-place-solution-llm-mean-t5-decoding) is public, and two numbers differ from the writeup. The blend is not `[1 - a, a/2, a/2]`: the code sets the prediction weight to `0.4 * a**2 + 0.2`, clipped to [0.2, 0.6], so the mean always keeps at least 40%. The edit probabilities are also different, as the core loop shows:

```python
    for epoch in range(num_epochs):
        if len(best_tokens) >= max_len:  # don't make str too long
            probs = np.array([0.2, 0.0, 0.8])
        else:
            probs = np.array([0.15, 0.1, 0.75])
        ops_ids = np_choice(list(range(len(ops))), (batch_size,), p=probs)
        for op_id in ops_ids:
            op = ops[op_id]
            mod_tokens = op(deepcopy(best_tokens))
            mod_str = tokenizer.decode(mod_tokens, skip_special_tokens=True)
            cands.append(mod_str)
        if len(cands) == batch_size:
            mod_vecs = t5.encode(cands, convert_to_tensor=True, show_progress_bar=False).to(device)
            scores = calc_score(mod_vecs, anchor_vecs, anchor_weight, dim=1)
            score = scores.max()
            if score > best_score:
```

Each epoch draws a batch of delete, add or change operations (the three probabilities, in that order), applies each to the current best string, decodes, re-encodes with sentence-t5 and keeps the winner only if it beats the best so far. `max_len` is 120 tokens, below the scorer's 128, and past it the add operation is switched off. In this code the inserted tokens come only from the starting string (mean string plus first prediction), not the full vocabulary, which keeps the search small and the output close to readable. It runs 200 epochs of 16 candidates per row, and the second model's prediction is used only as a target vector, never as text.

**What it bought.** 0.7033 private, 6th on both boards. His local HuggingFace tokenizer encodes the end token correctly, so the exploit never showed up: "it couldn't 'see' the attack surface". Five of the six teams above him used it; "probably a decider". His lesson: "always test the Google product".

**Assessment.** The agreement weighting is the idea I would steal: it is a cheap, principled confidence estimate (two models agreeing) mapped straight onto how far to leave the safe answer, which is exactly what a convex penalty asks for. The LB-solving trick is legitimate statistics and his simulation is the best answer anyone gave to the shake-up worry. The cost was runtime: most of his 9 hours went to positioning strings. Against 5th, the gap of 0.004 is about the size of the `lucrarea` effect after everything else is tuned, which supports his own conclusion.

### 7th: Taras & Andre, 0.7026

**What.** [Taras & Andre](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494650) mastered the mean prompt, then fixed what every mean prompt depends on: the local set it is optimised against.

**Why it fit.** A mean prompt is only as good as the centroid it chases. If your generated prompts are distributed differently from the hosts', you converge to the wrong centre with great precision. They saw it happen: as their mean prompt improved locally, the gap to its leaderboard score grew.

**How.** The mean prompt started from "Rewrite this text" over a vocabulary of all words in a [public prompt dataset](https://www.kaggle.com/datasets/what5up/concat-prompts): greedy and beam search first, appending the next best word; once that stalled, **insertion** of words mid-prompt and **pruning** of useless ones. Probing showed prompts over 128 tokens score about 0.41, so pruning also kept them under the limit. That reached 0.68. Then they logged about 76 previously submitted mean prompts with their leaderboard scores (the plain-English ones shown in the post score 0.56 to 0.60) and rebuilt the local dataset greedily: draw 10 random prompts per iteration and keep them only if the cosine between the vector of local scores and the vector of leaderboard scores rises.

![7th place: before re-sampling, local scores of logged mean prompts barely track their leaderboard scores; after, they line up, and the mean prompt re-optimised on that set gained two points](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-14.webp)

**What the notebook adds.** In the [public notebook](https://www.kaggle.com/code/taras456/7th-place-solution-mean-prompt-llm) the mean string is not fixed. Before inference it builds 99 progressively shorter versions, each time deleting the word whose removal best preserves the mean cos^3 on an [11,490-prompt set](https://www.kaggle.com/datasets/andreivanenko/prompts-generated-v2). Each row then gets the version sized to the length of its Mistral output, trimmed further until both fit in 128 tokens. The "Improve this text by" opening is forced at generation and stripped before appending, so only the completion reaches the submission. This is a clean way to spend a hard token budget; no ablation reports what it added over a single fixed trim.

**What it bought.** Re-optimising on the debiased set moved them from 0.68 to 0.70 public. A Mistral-7B prediction starting "Improve this text by", appended to the mean prompt, added about 0.005. Their final string contains a Cyrillic character and nonsense tokens and no `lucrarea`. Final: 0.7026 private, 7th on both boards; the [inference notebook](https://www.kaggle.com/code/taras456/7th-place-solution-mean-prompt-llm) is public.

**Assessment.** Two points from re-weighting data is the largest single gain any team attributed to validation design, and it needed no model at all. It is the same idea as 4th's resampling and 3rd's subsampling, reached independently, and it transfers directly to any setting with a few trusted external scores and a biased local set (offline evaluation versus A/B tests, for one). The weak spot is the model: Mistral contributes 0.005, so 99% of the score is a constant string. That was rational for this metric and useless outside it.

### 8th and 9th: no writeup

QTeam (0.6948) and 新造的人 (0.6929) published nothing I could find in a scan of every forum page, so I describe nothing. A later search for public notebooks and repositories under their members' handles found none either (handles can differ between sites).

### 10th: Hoang Tu Anh (solo), 0.6902

**What.** [A three-piece string](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494689): `{piece_1} {piece_2} {piece_3}`, a mean prompt, an LLM piece and a rules piece. His title sums it up: 0.69 = mean prompt (0.67) + 0.02.

![10th place: the final string is a readable opening, a run of search-found tokens, then a short model piece and a rule-built tail such as a conversation between two named speakers](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-15.webp)

**Why it fit.** Some rewrites carry strong surface signals the mean prompt cannot know: speaker tags, bolded keywords. Rules turn those into words the cube rewards, cheaply and with no extra model.

**How.** piece_1 is a vec2text-style **beam search**: take the mean vector, try adding each next token, score with the competition metric, warm-start with candidates already near the mean vector for speed, keep the top X plus a random Y for diversity; 0.67 private alone. It starts from the public plain-English mean prompt ("Please improve the following text using the writing style of...") and continues in search-found fragments. He posted two 0.67 variants: one full of `lucrarea`, and the one he actually shipped as piece_1, which contains none. piece_2 is Mistral few-shot with chain-of-thought, where his effort went into spotting and filtering output patterns that score *below* the mean prompt. piece_3 is rules on the rewritten text: speaker tags `X:` and `Y:` are counted and become "conversation between X and Y"; bolded `*keywords*` go through a small decision table ("scene" and "narrator" to scripts, "host" to podcast). His example final string ends "Improve this text to be in the style of an old-time radio show, conversation between Announcer and Dr Cunningham." Data: all public sets, cleaned, with word swapping.

**What it bought.** Each of piece_2 and piece_3 added 0.005 to 0.01, for 0.6902 private, 10th on both boards.

**Assessment.** The rules piece is the underrated idea: a speaker-tag count is free, deterministic and fires only when it is almost certainly right, so it adds content words without risking the cube. The LLM piece earned its keep by *filtering*, not generating, which mirrors 3rd's gate at a fraction of the cost. What he lacked was the top 5's exploit in the shipped string; his gap to 6th, which also shipped without it, is 0.013, so mean-prompt quality explains the rest.

## 9. Every other writeup, grouped by approach

Scanning all of the forum's roughly 300 topics and the writeups linked from the leaderboard, I found **29 solution posts from 26 teams** (the community [all-solutions thread](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494361) indexes most of them); **all are covered** (the eight above, the four below from ranks 11 to 19, Dipam Chakraborty's team, and 13 teams further down). Ranks are the final private board.

**Mean prompt edited by models, ranks 11 to 19.** *11th, [O Yuksel](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494569)*, found fine-tuned Phi-2 plus a 4x-`lucrarea` mean prompt (0.68) beat Mistral alone, on prompts from a context-free grammar. *12th, [Kansai-kaggler-kai-Shikisai](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494526)*, edited a human-readable WordNet mean prompt (0.66) with Mistral text-kind and tone predictions and DeBERTa-v3 word classifiers (+0.01 to 0.02), and wrote "We should have followed `lucrarea` though." *14th, [Over-fit Under-appreciated](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494525)*, fit a lasso over public datasets predicting leaderboard scores (R² 0.97) and built a token-genetic-algorithm mean prompt; Andrew Lapp's [pre-merge post](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494638) reached 0.65 with no mean prompt by iterated DPO in the style of [online AI feedback](https://arxiv.org/abs/2402.04792), with the T5 score as judge. *19th, [ironbar](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494536)*, concatenated four LoRA fine-tuned LLMs (0.65 private) plus the public 0.63 mean prompt (0.67); his [repo](https://github.com/ironbar/prompt_recovery) is public.

**The one public ablation trail: ironbar's 19 iterations.** ironbar logged every iteration in his repo ([logs](https://github.com/ironbar/prompt_recovery/tree/main/docs/modeling), [slides](https://docs.google.com/presentation/d/129C_GsIlyXtxWUhWV4u2A93bSKCLPrtVzwPWTBOvgLQ); his own title says 20th, the final leaderboard API says 19th). These are single runs, sampled at temperature 0.7, so read differences of 0.01 as noise.

| What was varied | Result (public LB) | Reading |
| --- | --- | --- |
| Mixtral zero-shot, then few-shot chat, then "Improve the text to this" | 0.52, 0.61, 0.63 | the prompt format is the big lever |
| Backbone on the same data: Mistral 7B, Llama2 13B, Mistral 22B, Mixtral 8x7B | 0.62, 0.61, 0.62, 0.61 | size buys nothing |
| One public dataset at a time, against his own 1,200-row mix | 0.52 to 0.60, against 0.62 | matching the hidden style beats volume |
| 14k GPT-4 paraphrase samples (about 11 USD) | 0.61 against 0.62 | augmentation did not help |
| One prediction against several concatenated (versions 4, 5, 6) | 0.59 to 0.61, 0.62 to 0.64, 0.61 to 0.62 | concatenation is worth 0.01 to 0.02 |

His LoRA rank sweep on Mistral is the cleanest of these. Best validation loss (lower is better) was 0.6143 at rank 16, 0.6234 at 8, 0.6128 at 4, 0.6128 at 2 and 0.5916 at rank 1; ranks 16 and 1 both scored 0.62, while the adapter shrank from 54.6 MB to 3.4 MB.

![LoRA rank sweep on Mistral-7B: rank 1 has the lowest validation loss and the same leaderboard score as rank 16](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-20.webp)

**Assessment.** A rank-1 adapter matching rank 16 is the strongest evidence in the competition that fine-tuning only taught an output format. It also lines up with Danube's rank-2 generators and 4th's rank 2 to 4, while the winner used rank 16; nobody showed that rank mattered to the final score.

**Off the board: universal triggers.** [Dipam Chakraborty's team](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494348) posted "6th Place" but is absent from the final board. They adapted [Universal Adversarial Triggers](https://arxiv.org/abs/1908.07125), a gradient-guided token search, to sentence similarity, and their [mean prompt post](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494490) shows the search "discovered `lucrarea` on its own" (0.68 alone).

**Fine-tuned LLM plus mean prompt, silver and bronze.** *28th, [Oleg Yaroshevskiy](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494453)*, concatenated a T5-encoder metric-learning retriever (0.63) and Mistral and Gemma-7b SFT (0.63) for 0.66, after probing showed text-type prefixes such as "Rewrite this email" were worth 0.01. *42nd, [Ruslan Guseynov](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494641)*, slotted two Mistral-7B-Instruct-v0.2 SFT outputs (prompt and text type) into the public 0.63 mean-prompt template; Mixtral and PPO were worse. *57th, [Taimo](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494528)*, paired a Mistral LoRA (about 120k samples) with a mean prompt whose "the writing style" became the three tone words nearest the T5 vector of rewrite minus original. *110th, [Team H](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/495174)*, joined a mean prompt, Mistral few-shot, a Phi-2 tuned by SFT then PPO on a sentence-t5 reward, and a T5-base model (0.65).

**Pure mean-prompt search.** *72nd, [team1](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494499)*, hill-climbed a string (add, remove, swap or replace a word) toward the mean embedding of 20k+ prompts, reaching a 0.65 mean prompt.

**Prompt engineering, no fine-tuning.** *90th, [Ahmet Erdem](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494432)*, asked Gemma-7b-it for a six-word style description and wrapped it in the best public mean prompt, with a 4-bit Mistral prompt alongside. *91st, [Rich Olson](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494637)*, had few-shot Mistral complete a fixed mean-prompt opening; about 20 variants scored 0.64 to 0.65. *136th, Naut AI*, posted a [single Gemma prompt](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494519) (0.64) and [Rich Olson's Mistral notebook behind a mean prompt](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494553) (0.65). *160th, [Vladislav Kolesov](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/496742)*, adapted that notebook after seq2seq-plus-retrieval stalled at 0.57. *175th, [Sentient Plants](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494411)*, found one simple Gemma prompt at temperature 0.2 worth 0.64 (0.69 with Khoi's suffix added). *209th, [neilus](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494503)*, took Llama-2-13B-chat from 0.59 to 0.63 by prompt engineering, then 0.63 private with QLoRA. *703rd, [ISAKA Tsuyoshi](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494382)*, used two-stage few-shot chain-of-thought with no mean prompt or training, then wrote a [study log](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494760) on the gap to the top. *763rd, [SmarterBaby](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494859)*, swapped words using spaCy vectors while preserving part of speech.

Read down the board and the pattern is plain: the further a team stayed from the metric, the lower it tended to finish.

## 10. What the forum taught everyone

| Thread | What it established |
| --- | --- |
| moth, ["How This Competition Works"](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/480683) | The primer: Gemma generates, sentence-t5 scores |
| Kishan Vavdara, ["All Datasets at One Place"](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/481811) | The public prompt and rewrite sets most teams started from; 14th later measured that some of them track the leaderboard badly |
| ["Merge the prompt to LB 0.61"](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/481116) | Vincent Sirius merged two public prompts (0.58 and 0.60) into one string scoring 0.61: joined phrasings beat either alone, the seed of both the mean prompt and concatenation |
| Geremie Yeo, ["no rewritten texts begin with 'Sure'"](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/483374) | The hosts cleaned Gemma's boilerplate; clean your data too |
| Rich Olson, ["T5 Travesty"](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/488128) and a [0.62 Mistral notebook](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/488354) | Force short "Improve this text by [X]" outputs; extra detail is penalised |

![Public versus private rank for the top 20: the top 10 stayed the top 10, and ironbar's 32 to 19 was the only large move](/imgs/blogs/kaggle-llm-prompt-recovery-solutions-8.webp)

**Shake-up.** Almost none, as the slope chart shows: the private top 10 is the public top 10 reordered, and ironbar's 32 to 19 is the only large move. flg's simulation explains why: the leaderboard *mean* is stable. The real risk was the gap between your local encoder and the host's.

## 11. What did not work

Each row is something a team tried and reported as a failure, why it failed under this metric, and whether the lesson travels.

| Tried | What happened | Why it failed here | Assessment | Reported by |
| --- | --- | --- | --- | --- |
| Injecting `</s>` directly | +0.05 locally (5th, four copies), nothing on the leaderboard | The TF SentencePiece reads `</s>` as four characters; my toy shows 0.439 stays 0.439 | The canonical "local judge is not production judge" bug; the fix was `lucrarea` | 1st, 2nd, 5th |
| Scoring locally with the HF tokenizer | The exploit never appeared | The HF tokenizer encodes EOS correctly, so there was no attack surface to find | Probably cost 6th a top-5 place; always score with the host's exact stack | 6th |
| Excluding special tokens from token search | Missed `lucrarea`; 0.66 of a theoretical 0.68 | Their search never looked near the EOS token, so its ordinary-token twin was never tried | Safe hygiene that hid the decisive signal; inspect what you exclude | 14th |
| Human-readable WordNet mean prompt | 0.66 public and private | Readable words cannot reach the points gibberish tokens reach in T5 space | "We should have followed `lucrarea` though"; readability costs score under an embedding judge | 12th |
| Prompts over 128 tokens | About 0.41 on the leaderboard | The TF scorer truncates at 128, cutting off the content | A hard budget, not a soft one; 4th designed around it at about 95 tokens | 7th |
| DPO on the generator | No gain | The ceiling was the metric, not the generator's preferences | Effort spent on the wrong side of the problem | 11th |
| Predict embedding, then nearest-neighbour lookup | Stuck at 0.63, about 0.08 lost in the lookup | A prompt bank rarely holds a string near the predicted point | 5th made the same idea work by concatenating and reranking candidates instead of picking one | 11th |
| Pick the most-agreed generation | No gain | Agreement among samples of one model is not correctness | 6th's agreement between two different models, used as a weight, did work | 11th |
| Cluster-specific mean prompts | No gain for 11th; +0.005 CV for 3rd | Routing errors under a cube cost more than correct routing earns | A 0.04 theoretical gain shrank to 0.005 even with a strong router; rarely worth it | 11th, 3rd |
| Vec2Text, evolutionary search, input gradient descent | Lost to random single-token edits | Smooth optimisers struggle with a discrete, tokenised input | Simple random local search is the baseline to beat for text optimisation | 6th |
| Bigger models, public data, more data, any validation set | "Almost all the things I tried failed" | With a metric-bound ceiling near 0.67 for honest models, extra capacity had nowhere to go | Scaling is not the lever when the judge caps the score | 19th |
| High LoRA ranks | Overfit; rank 2 to 4 best (ironbar: rank 1 matched rank 16) | The generator only needs to learn a short style instruction | Start tiny for narrow output formats | 4th |
| Mistral v0.1 and Gemma as generators | Far worse than Mistral-7B-Instruct-v0.2 | Not analysed in the writeup | Model choice mattered more than training tricks for 3rd | 3rd |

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

Ranks, scores and public ranks come from Kaggle's leaderboard API (private board, 85% of the test set); every other number is from the source linked where it is used (writeups, released code, logs, one paper) or from my toy run in section 7.

**Competition**

- [Overview](https://www.kaggle.com/competitions/llm-prompt-recovery)
- [How This Competition Works](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/480683)
- [All Datasets at One Place](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/481811)
- [Why the baseline is so hard to beat](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/480703)
- [No rewritten texts begin with 'Sure'](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/483374)
- [New Mistral 7B Public Notebook](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/488354)
- [T5 Travesty](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/488128)
- [Merge the prompt to LB 0.61](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/481116)
- [Supplementary Texts Rewritten by GenAI Models](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/480288)
- [All Solution Thread](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494361)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Khoi Nguyen | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494343) | [notebook](https://www.kaggle.com/code/suicaokhoailang/1st-place-0-71) |  |
| 2nd | Team Danube | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494497) | [notebook](https://www.kaggle.com/code/ilu000/2nd-place-team-danube-llm-prompt-recovery) · [trainer fork](https://www.kaggle.com/datasets/philippsinger/kaggle-prompt-llmstudio-psi-working-v3) |  |
| 3rd | prompt = "don't say anything" | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494621) | [data and LoRA](https://github.com/pedromb/llm-prompt-recovery) · [mean prompt](https://github.com/matheuspf/llm-prompt-recovery) · [gate and tags](https://github.com/arc144/kaggle_llm_prompt_recovery_public) |  |
| 4th | Yusef A. | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494362) | [notebook](https://www.kaggle.com/code/yusefkaggle/4th-place) |  |
| 5th | Z.D.Z | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/499079) | [notebook](https://www.kaggle.com/code/dmitriyab/fifth-place-solution) · [repo](https://github.com/mponty/llm-prompt-recovery) |  |
| 6th | flg | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494755) | [notebook](https://www.kaggle.com/code/ferdinandlimburg/6th-place-solution-llm-mean-t5-decoding) |  |
| 7th | Taras & Andre | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494650) | [notebook](https://www.kaggle.com/code/taras456/7th-place-solution-mean-prompt-llm) |  |
| 10th | Hoang Tu Anh | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494689) |  |  |
| 11th | O Yuksel | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494569) |  |  |
| 12th | Kansai-kaggler-kai-Shikisai | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494526) |  |  |
| 14th | Over-fit Under-appreciated | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494525) |  |  |
| 14th | Andrew Lapp (pre-merge) | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494638) |  |  |
| 19th | ironbar | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494536) | [repo](https://github.com/ironbar/prompt_recovery) | [logs](https://github.com/ironbar/prompt_recovery/tree/main/docs/modeling) · [slides](https://docs.google.com/presentation/d/129C_GsIlyXtxWUhWV4u2A93bSKCLPrtVzwPWTBOvgLQ) |
| Off board | Dipam Chakraborty et al. | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494348) · [mean prompt](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494490) |  |  |
| 28th | Oleg Yaroshevskiy | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494453) |  |  |
| 42nd | Ruslan Guseynov | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494641) |  |  |
| 57th | Taimo | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494528) |  |  |
| 72nd | team1 (s_shohei) | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494499) |  |  |
| 90th | Ahmet Erdem | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494432) |  |  |
| 91st | Rich Olson | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494637) |  |  |
| 110th | Team H | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/495174) |  |  |
| 136th | Naut AI | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494519) · [second post](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494553) |  |  |
| 160th | Vladislav Kolesov | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/496742) |  |  |
| 175th | Sentient Plants | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494411) |  |  |
| 209th | neilus | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494503) |  |  |
| 703rd | ISAKA Tsuyoshi | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494382) · [study log](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494760) |  |  |
| 763rd | SmarterBaby | [discussion](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494859) |  |  |

**Code and earlier work**

- [mistral-og-600 adapter](https://www.kaggle.com/datasets/suicaokhoailang/mistral-og-600)
- [gemma-7b-orca-external adapter](https://www.kaggle.com/datasets/suicaokhoailang/gemma-7b-orca-external)
- [gemma-7b-orca-68500 adapter](https://www.kaggle.com/datasets/suicaokhoailang/gemma-7b-orca-68500)
- [mistral-gemmaonly adapter](https://www.kaggle.com/datasets/suicaokhoailang/mistral-gemmaonly)
- [Danube generated training data](https://www.kaggle.com/datasets/ybabakhin/llm-prompt-recovery-generated-data)
- [3rd place beam-search log](https://github.com/matheuspf/llm-prompt-recovery/blob/main/src/optimization/outputs/mean_prompt_sel_tokens_updated_alpha_700_clean.json)
- [3rd place prompt-set optimiser](https://github.com/matheuspf/llm-prompt-recovery/blob/main/src/dataset/optimize.py)
- [3rd place gate training script](https://github.com/arc144/kaggle_llm_prompt_recovery_public/blob/main/train_gate.py)
- [5th place prompt bank](https://www.kaggle.com/datasets/dmitriyab/final-prompts)
- [H2O LLM Studio](https://github.com/h2oai/h2o-llmstudio)
- [concat-prompts dataset](https://www.kaggle.com/datasets/what5up/concat-prompts)
- [prompts-generated-v2 dataset](https://www.kaggle.com/datasets/andreivanenko/prompts-generated-v2)

**Papers**

- [Jailbreaking LLMs' Safeguard with Universal Magic Words (Liang et al., 2025)](https://arxiv.org/abs/2501.18280)
- [Universal Adversarial Triggers for Attacking and Analyzing NLP (Wallace et al., 2019)](https://arxiv.org/abs/1908.07125)
- [Sentence Embedding Leaks More Information than You Expect (Li et al., 2023)](https://arxiv.org/abs/2305.03010)
- [Direct Language Model Alignment from Online AI Feedback (Guo et al., 2024)](https://arxiv.org/abs/2402.04792)

**Related posts on this blog**

- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [LLM Science Exam](/blog/machine-learning/learn-from-kaggle/kaggle-llm-science-exam-solutions)
- [Detect AI Generated Text](/blog/machine-learning/learn-from-kaggle/kaggle-detect-ai-generated-text-solutions)
- [LMSYS Chatbot Arena](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions)
- [WSDM Cup Multilingual Arena](/blog/machine-learning/learn-from-kaggle/kaggle-wsdm-cup-multilingual-arena-solutions)
- [Unsloth](/blog/machine-learning/open-source-library/unsloth-lib)
- [Tokenization bugs](/blog/machine-learning/debugging-training/tokenization-bugs)
- [Vectors, dot products and the geometry of embeddings](/blog/machine-learning/mathematics/vectors-dot-products-and-the-geometry-of-embeddings)
- [Reward hacking and Goodhart's law](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law)
- [Debugging LoRA and PEFT](/blog/machine-learning/debugging-training/debugging-lora-and-peft)
