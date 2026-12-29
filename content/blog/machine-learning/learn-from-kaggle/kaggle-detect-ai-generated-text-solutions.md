---
title: "LLM Detect AI Generated Text: how the top 20 teams won by building the right data"
date: "2026-10-28"
publishDate: "2026-10-28"
description: "All 41 DAIGT solution writeups on Kaggle, with the top 10 dissected down to their code and ablations: why a diverse synthetic corpus beat every clever model, how typo noise flipped from signal to attack, and why the public leaders fell."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "ai-text-detection", "synthetic-data", "deberta", "tf-idf", "data-augmentation", "domain-adaptation", "roc-auc"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 54
---

> **TL;DR.** In LLM Detect AI Generated Text (DAIGT, 2023 to 2024), 4,358 teams had to tell student essays from LLM essays with almost no generated training data. The winners (Udbhav Bamba, Raja Biswas and Nicholas Broad, private AUC 0.987824) said it plainly: "the modeling approach was less important", because a 160k-row training mix built for diversity made several single models score above 0.970. The decisive lever was **data**. The one lesson: when the hidden test comes from generators you cannot see, the winning move is to cover the space of generators, decoding settings and noise, not to fit the leaderboard you can see.

![The lever strip with Data lit: DAIGT was decided by a training set that matched the hidden essays](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-1.webp)

The strip above is this series' frame: five levers (data, retrieval, model fit, test-time compute, metric insight), the decisive one lit. The winners' best single model was a 7B LLM, but 2nd place used only DeBERTa, and 6th and 8th fine-tuned no neural network at all. What they shared was a training set that looked more like the hidden test than anyone else's.

It also had one of the biggest shake-ups in Kaggle NLP: the public leader finished 9th, and a forensics researcher who spent four or five days on it jumped from public rank 2,995 to private 6.

This post covers all 41 published team writeups. Ranks 1 to 9 are dissected in depth, including the repositories, notebooks, slides and datasets the teams released outside Kaggle's forum (10th published nothing). The rest of the top 20 gets a short analysis each, and the 27 writeups below it one sentence each. If you are new to the series, start with [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work).

## 1. The task in 60 seconds

Vanderbilt University and The Learning Agency Lab asked: was this middle or high school essay written by a student or by an LLM? You output a probability that each essay is generated. From 2023-10-31 to 2024-01-22 it drew 4,358 teams, 5,264 competitors and 110,052 submissions.

![Notebook budget card and an illustrative obfuscated essay: two human-only train prompts, a hidden multi-prompt test with injected character noise](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-2.webp)

The data is the trap. Roughly 10,000 essays were written in response to 7 prompts. The training set covered only 2 of them, and it was "nearly all" human: a handful of generated examples and a line telling you that "you may wish to generate more essays". The hidden test of about 9,000 essays came from the other prompts and from "multiple, unknown generative models". The public leaderboard scored 46% of the test; the private leaderboard, which paid out, scored the rest.

The budget: a CPU or GPU notebook, up to 9 hours, internet off, external data allowed, 3 final submissions. Prize money totalled USD 110,000 across two tracks. The leaderboard track paid USD 20k, 10k, 8k and 7k for 1st to 4th and USD 5k each for 5th to 7th. A separate **efficiency track** for CPU-only notebooks paid USD 20k, 10k, 8k, 7k and 5k, scored by a formula that trades AUC against runtime:

$$
\text{Efficiency} = \frac{\text{AUC}}{\text{Benchmark} - \max\text{AUC}} + \frac{\text{RuntimeSeconds}}{32400}
$$

Lower is better (Benchmark is the sample submission's AUC, so the first term is negative). The efficiency writeups, ranks as their authors state them, are in section 9.

Two early discoveries reshaped the problem. Nicholas Broad showed the training essays were exact matches for essays in the public **PERSUADE 2.0** corpus (also behind the Feedback Prize competitions) and listed its 15 prompts ([452172](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/452172)); Carl McBride Ellis then identified which 7 the test used. The human side was public. The generated side, which models the hosts used and how they sampled them, was the unknown.

## 2. The metric, worked on a toy

The score was ROC AUC on your generated probability. AUC has a simple reading: pick one generated essay and one human essay at random, and AUC is the probability that your model scores the generated one higher.

$$
\text{AUC} = \frac{1}{|G|\,|H|} \sum_{g \in G} \sum_{h \in H} \mathbf{1}\left[s(g) > s(h)\right]
$$

Here $G$ is the set of generated essays, $H$ the set of human essays, $s(\cdot)$ your score, and ties count one half.

![ROC AUC on a toy: 4 generated and 4 human scores, 13 of 16 pairs correctly ordered, AUC 0.8125](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-3.webp)

Take four generated essays scored 0.90, 0.80, 0.55, 0.30 and four human essays scored 0.60, 0.40, 0.20, 0.10. There are ${4 \times 4 = 16}$ pairs. The two top generated scores beat all four humans (8 pairs). The essay at 0.55 beats three humans but loses to the one at 0.60. The essay at 0.30 beats two and loses to two. That is ${8 + 3 + 2 = 13}$ correct pairs, so AUC $= 13/16 = 0.8125$.

The actual values never enter: replace every score by its rank and nothing changes. Two consequences:

- **Calibration is irrelevant.** Output 0.51 for every generated essay and 0.49 for every human one, and you score a perfect 1.0.
- **Rank averaging is the natural ensemble.** Models with very different score scales (an SVM margin, a softmax, a log-probability statistic) blend cleanly once converted to ranks. The winners did exactly that.

The leaderboard was also extremely compressed at the top: the 1st place's 0.987824 and the 20th's 0.932606 are 0.055 apart. In pair terms, 0.988 means roughly 1 mis-ordered pair in 80.

## 3. What made it hard

Three things, each of which ended up defining a family of solutions.

**No labelled positives, and an unknown generator distribution.** Radek Osmulski's 500 shared essays were the first positives, and Darek Kłeczek's DAIGT V2 and V4 datasets became most teams' base. But any dataset you generate encodes your models, prompts and sampling; fit it too well and you detect *your* LLM, not the hosts'.

**No trustworthy validation.** 4th: the models "all had perfect CV scores". 8th: CV "always close to 1". 13th: "practically none". A validation set generated by your own pipeline measures nothing about the hosts' generators.

**Injected character noise.** The test essays contained artificial character-level obfuscations that do not appear in PERSUADE; 4th place concluded they were "completely random" insertions and replacements. Others found systematic patterns as well. The 11th-place slides show one essay with an extra "i" before most t's ("Senaitor", "Elecitoral"). The hosts never published the process.

![Typo noise as signal, then as attack: human typos separate classes in train, injected noise erases that in test, and the fix injects typos into 30 percent of generated essays and lets a BPE tokenizer turn them into features](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-4.webp)

Typos were the easiest signal: students make them, LLMs do not, and a "Find Typos" thread scored 0.714 by counting them. The obfuscation put typos into generated essays too, so "typo means human" became systematically wrong. The field split two ways: **remove** the noise (spell checkers, a T5 deobfuscator, Levenshtein correction) or **train through** it (inject typos into generated training essays so they stop carrying the label). Removing it was the riskier bet.

## 4. Top-20 scorecard

Ranks and scores are from the Kaggle leaderboard API. "Public → private" is the move from public rank to private rank.

| Rank | Team | Private AUC | Public → private | Key idea | Source |
|---|---|---|---|---|---|
| 1 | Udbhav Bamba, Raja Biswas, Nicholas Broad (4 emoji) | 0.987824 | 9 → 1 | 160k diverse "datamix"; five model types, rank-averaged | [473295](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/473295) |
| 2 | Guanshuo Xu | 0.983412 | 17 → 2 | DeBERTa pretrained on 500k SlimPajama pairs, adapted on student-mimicking essays | [470395](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470395) |
| 3 | nlp team | 0.974994 | 15 → 3 | DeBERTa on about 1M web-text continuations + pseudo-labelled TF-IDF | [470333](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470333) |
| 4 | Ertugrul & Chase | 0.973915 | 3 → 4 | BPE TF-IDF with typo augmentation + Mistral probability features + DeBERTa | [470179](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470179) |
| 5 | Linguistic Ninjas | 0.972147 | 22 → 5 | 1.7M rows; test-time distillation into short-context students | [470093](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470093) |
| 6 | Davide Cozzolino | 0.969132 | 2,995 → 6 | Phi-2 entropy statistics, One-Class SVM on human essays only | [471831](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471831) |
| 7 | Hao Mei | 0.965133 | 2,357 → 7 | Base-model generations; one DeBERTa-v3-large | [470643](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470643) |
| 8 | Abdullah Meda | 0.956501 | 1,031 → 8 | GPT-2 perplexity + GLTR features on 800k rows | [470224](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470224) |
| 9 | LLMLab | 0.947710 | 1 → 9 | ~60% TF-IDF + deobfuscation + DeBERTa/RoBERTa | [470255](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470255) |
| 10 | IC2 | 0.947353 | 1,880 → 10 | unknown | no writeup |
| 11 | Data Driven Poets | 0.944266 | 1,033 → 11 | CPU-only TF-IDF, adversarial row filter, pseudo-labels | [slides](https://teitlax.github.io/kaggle_llm/) |
| 12 | Uesugi Erii | 0.942678 | 168 → 12 | 820k RefinedWeb rows; TF-IDF 0.85 : DeBERTa 0.15 | [470396](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470396) |
| 13 | RB | 0.938988 | 41 → 13 | Transformers only, ~45k rows | [470593](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470593) |
| 14 | takaito | 0.936732 | 117 → 14 | TF-IDF + untuned OpenAI detector feature + pseudo-labels | [470193](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470193) |
| 15 | FakeDetectLab | 0.935624 | 13 → 15 | unknown | no writeup |
| 16 | 冲冲冲！ | 0.934437 | 2,635 → 16 | unknown | no writeup |
| 17 | Magus | 0.933942 | 7 → 17 | unknown | no writeup |
| 18 | ai galvatron | 0.933833 | 66 → 18 | Adversarial data selection; TF-IDF + 7B LLMs | [470061](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470061) |
| 19 | Darek Kłeczek | 0.932794 | 39 → 19 | Robustness-first blend by the DAIGT dataset author | [470181](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470181) |
| 20 | Shimataro | 0.932606 | 44 → 20 | unknown | no writeup |

Gold went to the top 18. Of the top 20, only ranks 1 to 5, 9, 15 and 17 started in the public top 25.

## 5. The top-20 landscape

![Technique matrix for the top 20: 15 documented teams, which techniques each used, and question marks for the 5 teams without any public material](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-32.webp)

The matrix counts techniques across the 15 documented teams (14 writeups and the 11th-place slides). The other 5 stay unknown, not guessed.

**Table stakes.** A DeBERTa-family classifier (10 of 15), DAIGT V2 or V4 as starting data, and no cross-validation anyone trusted, so robustness was decided by reasoning.

**What separated the top 5 from 6 to 20.** First, scale and diversity of *their own* generated data: 7 of 15 generated more than 100k rows, including four of the top five (4th instead merged about 700k public rows). Six of those seven used web text (Pile, SlimPajama, RefinedWeb) as human and AI pairs, popularised by James Day's thread. There, about 500k Pile continuations from 12 LLMs lifted a DeBERTa from roughly 0.75 to 0.80 up to 0.958 to 0.963 public. Second, an explicit **domain-adaptation** step that pulled the general detector back toward student essays: student-mimicking generators (2nd), test-time distillation (5th), or confident pseudo-labels on the test set (1st, 3rd, 4th).

**A different road to gold.** Ranks 6 and 8 fine-tuned no neural model. They fed frozen language-model statistics to a classical classifier, and 14th used an off-the-shelf detector the same way.

**Where the leaderboard misled.** Test-vocabulary TF-IDF, a vectoriser fitted on the test essays themselves, appears in 8 of 15 finals (7th only as a tie-breaker). Among the top five only 3rd and 4th kept it, both beside large transformers. The heaviest users of it (9th at about 60%, 11th at 100%, 12th at 85%) finished behind every top-8 team.

**Contradictory findings.** The writeups disagree on four things:

| Question | Said yes | Said no | Context from the writeups |
|---|---|---|---|
| Fine-tune an LLM on PERSUADE to generate student-like essays? | 1st, 2nd | 12th (quality dropped), 13th | 13th used an *Instruct* model; 2nd used base models |
| Fine-tune a 7B LLM as the classifier? | 1st (best single model, 0.984) | 12th (0.642 LB), 13th (0.69 private) | 1st had the 160k diverse mix; 12th had 82k rows |
| Correct the typos before classifying? | 3rd (only above 15 errors), 9th, 19th | 8th, 12th (hurt) | 9th: fix *systematic* errors, inject random ones |
| MLM pretraining on test text? | 1st (from-scratch DeBERTa-small) | 7th (0.689), 13th | 1st only for one tiny ensemble member |

## 6. The winning solution, explained

The 1st-place team left the best paper trail in the competition: a short writeup by Raja Biswas ([470121](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470121)), a long one by Nicholas Broad ([473295](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/473295)), an MIT-licensed repository ([rbiswasfc/llm-detect-ai](https://github.com/rbiswasfc/llm-detect-ai)), the full [inference notebook](https://www.kaggle.com/code/nbroad/r100-ensemble), and the training data itself ([ai-mix-v26](https://www.kaggle.com/datasets/conjuring92/ai-mix-v26)). Their thesis fits in one sentence: "The modeling approach was less important, as we had multiple single models in the 0.970+ range due to the quality of the dataset."

![First place: a 160k datamix of about 40k human and 120k generated essays feeds five models whose private AUCs range from 0.943 to 0.984, rank-averaged to 0.987824](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-6.webp)

### The intuition: cover the space, then plug the holes

The hosts' generators are an unknown region of text space. You cannot sample that region, but you can surround it with many model families, decoding settings and kinds of noise, so that wherever it sits, something nearby is in your training set. The team built the mix in numbered versions. Each version targeted the blind spots of the detector trained on the previous one.

A toy shows why coverage beats volume. Each simulated generator shares one weak "machine" trait and has one strong quirk of its own. The number of generated rows stays fixed at 3,000, and only the number of generators changes:

```python
# Illustrative toy, not the team's code: same number of rows, more generators.
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(0)
DIM, ROWS = 40, 3000
machine = rng.normal(size=DIM)
machine /= np.linalg.norm(machine)               # the trait every generator shares

def generator():
    """One LLM + decoding setup: a weak shared trait and a strong quirk of its own."""
    quirk = rng.normal(size=DIM)
    return 1.2 * machine + 3.0 * quirk / np.linalg.norm(quirk)

def sample(center, n):
    return center + rng.normal(size=(n, DIM))

unseen = [generator() for _ in range(50)]        # the hosts' generators
for k in (1, 3, 10, 30, 100):
    scores = []
    for _ in range(8):
        gen = np.vstack([sample(generator(), ROWS // k) for _ in range(k)])
        hum = sample(np.zeros(DIM), len(gen))
        X, y = np.vstack([gen, hum]), np.r_[np.ones(len(gen)), np.zeros(len(hum))]
        clf = LogisticRegression(max_iter=500).fit(X, y)
        own = roc_auc_score(y, clf.decision_function(X))
        Xt = np.vstack([sample(g, 40) for g in unseen] + [sample(np.zeros(DIM), 2000)])
        yt = np.r_[np.ones(2000), np.zeros(2000)]
        scores.append((own, roc_auc_score(yt, clf.decision_function(Xt))))
    own, new = np.mean(scores, axis=0)
    print(f"{k:3d} generators x {ROWS // k:4d} rows: own data {own:.3f}, unseen generators {new:.3f}")
```

```console
  1 generators x 3000 rows: own data 0.989, unseen generators 0.598
  3 generators x 1000 rows: own data 0.928, unseen generators 0.645
 10 generators x  300 rows: own data 0.857, unseen generators 0.727
 30 generators x  100 rows: own data 0.807, unseen generators 0.749
100 generators x   30 rows: own data 0.798, unseen generators 0.764
```

This is the competition in five lines. With one generator the detector looks nearly perfect on its own data, because it learned a quirk, and it is close to useless elsewhere. As generators are added, the score on its own data *falls* and the score on unseen generators *rises*. Local validation points the wrong way, which is what team after team reported.

### The mechanism: the datamix

The writeup describes about 160k rows, about 40k of them human:

- **Human text:** all 15 PERSUADE prompts (not only the 7 in the test), plus ELLIPSE, NarrativeQA, Wikipedia, NLTK Brown, IMDB reviews and the human side of the GPT-2 output dataset.
- **Generated text, four sources:** proprietary LLMs (gpt-3.5, gpt-4, claude, cohere, gemini, palm); open LLMs (llama, falcon, mistral, mixtral); existing sets (a DAIGT V2 subset, OUTFOX, Ghostbuster data and others); and LLMs fine-tuned on PERSUADE (mistral, llama, falcon, deci-lm, t5, pythia, BLOOM, GPT2).
- **Attack augmentations** on a random subset: character deletion, insertion and swap, spelling correction, synonyms, obfuscation, back-translation, random capitalisation and sentence swaps.

The released file is a little different from the round numbers. Counting it gives 167,446 rows, 130,834 generated and 36,612 human, so about 78% generated. The 7 competition prompts have 12k to 14k rows each and the other 8 PERSUADE prompts 6k to 9k. That matches Biswas's own explanation of why private went up: "we prioritized essay generation for the test prompts". The team did not publish counts per source or the augmentation probabilities.

**The fine-tuned generators** came in three designs: instruction tuning from essay metadata to essay, holding one prompt out of training and generating only that prompt, and writing one discourse span conditioned on the rest of the essay. Generation is where the diversity is manufactured. This is the loop from [`generate_r_clm.py`](https://github.com/rbiswasfc/llm-detect-ai/blob/1e82418d012fcc8a1c982da01c338a37ab409b2e/code/generate_r_clm.py#L136-L158) (MIT, shortened):

```python
for i in range(n_examples):
    temperature = 0.5 + 1.5 * random.random()
    top_k = random.randint(128, 256)
    penalty_alpha = random.random()
    guidance_scale = 1.0 + 0.25 * random.random()
    eta_cutoff = 1e-4 + 5e-4 * random.random()
    generation_config = GenerationConfig.from_pretrained(
        cfg.base_model_path,
        do_sample=True,
        temperature=temperature,
        top_k=top_k,
        penalty_alpha=penalty_alpha,
        guidance_scale=guidance_scale,
        max_new_tokens=cfg.max_num_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eta_cutoff=eta_cutoff,
        suppress_tokens=out_of_corpus_token_ids,
    )
```

Three details carry the idea. Every knob is redrawn *per prompt*, so no single decoding signature repeats: temperature spans 0.5 to 2.0 and top-k 128 to 256. The last argument, `suppress_tokens`, bans every vocabulary item that never occurs in PERSUADE, so a generated essay cannot give itself away with a word no student used. And the prompt itself ends with the first 16 to 64 characters of a real student essay, which forces the model to continue in a student's voice. The table of base models runs from GPT-2 and OPT-125m up to Mistral-7B, LLaMA2-13B-Tiefighter and Pythia-12B, mostly with rank 16 LoRA and one or two epochs.

**Soft labels.** The team says that essays from instruction-tuned LLMs got a label below 1. The older mix file, v16, shows what this looked like: whole blocks of rows share a label such as 0.05, 0.9 or 0.95, and there are 1,081 distinct values. The final v26 file has only 0 and 1. So the two Mistral checkpoints in the ensemble were trained on different label philosophies as well as different data, and the team does not say how each value was chosen.

### The models

| Model | Private | Public | What it adds |
|---|---|---|---|
| Mistral-7B-v0.1 QLoRA classifier | 0.984 | 0.966 | The strongest reader |
| Ghostbuster re-implementation | 0.974 | 0.957 | Token probabilities, no fine-tuned classifier |
| Similarity baseline by Ahmet Erdem, modified | 0.971 | 0.957 | Neighbours in the test set itself |
| DeBERTa-v3-large, ranking loss | 0.963 | 0.961 | A different loss and architecture |
| DeBERTa-v3-small trained from scratch at inference | 0.943 | 0.942 | A tokenizer that has seen the test noise |

![First place, public against private for each member: every model gained, Mistral by 0.018, and the blend beats all of them](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-17.webp)

All five went up from public to private, which no TF-IDF-heavy team in the top 20 reported. The writeup also claims each model alone "would have been in the gold medal range". That is slightly generous: gold ended at rank 18 (0.933833), so even 0.943 qualifies, but 0.943 would have ranked 12th, well outside the prizes.

**Mistral-7B.** The essay is followed by a question, `Is the essay generated by AI?`, and padding and truncation happen on the left so the question always survives. The hidden state of the last token goes through one linear layer into a binary cross-entropy loss. The [configuration](https://github.com/rbiswasfc/llm-detect-ai) is one epoch at 1,296 tokens, learning rate 2e-5 for the adapter and ten times less for the head, 4-bit quantisation, about 3 to 4 hours on four A100s. One correction to the writeup: it reports LoRA rank 64 on the q, k, v and o projections, but the four published adapters are rank 8 with alpha 16 on q and k only. A much smaller adapter than advertised was enough.

**DeBERTa with a ranking loss.** AUC counts correctly ordered pairs, so this model trains on pairs. The loss from [`r_ranking/ai_model.py`](https://github.com/rbiswasfc/llm-detect-ai/blob/1e82418d012fcc8a1c982da01c338a37ab409b2e/code/r_ranking/ai_model.py#L8-L20) (MIT):

```python
def get_ranking_loss(logits, labels, margin=0.7):
    logits = torch.sigmoid(logits)
    labels1 = labels.unsqueeze(1)
    labels2 = labels.unsqueeze(0)

    logits1 = logits.unsqueeze(1)
    logits2 = logits.unsqueeze(0)

    y_ij = torch.sign(labels1 - labels2)
    r_ij = logits1 - logits2

    loss = torch.clamp(-r_ij*y_ij + margin, min=0.0).mean()
    return loss
```

`y_ij` is +1 when essay *i* is generated and *j* is human, and the loss is zero only once *i* outscores *j* by 0.7. Pairs with equal labels add a constant and no gradient. The data collator adds the more interesting part: with probability 0.8 it builds the batch from a *single prompt*, so the model compares essays on the same topic and cannot use topic as a shortcut. Broad was candid about the motive: "It was just an experiment ... Kept it for diversity."

**Ghostbuster, simplified.** The original [Ghostbuster](https://huggingface.co/papers/2305.15047) searches over combinations of token-probability features. The team "had a hard time in getting Ghostbuster to work" and removed the search. What remains is a fixed grid: four probability sequences (Llama-7B, a TinyLlama fine-tuned on PERSUADE, a unigram and a trigram model) and their six pairwise ratios, each summarised by ten statistics.

![Ghostbuster as first place ran it: four probability curves and six ratios, ten statistics each, give 100 features for an SVM and a random forest](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-19.webp)

The code has a quirk we have not seen discussed. The writeup lists 10th, 25th, 75th and 90th percentiles, but [`symbolic.py`](https://github.com/rbiswasfc/llm-detect-ai/blob/1e82418d012fcc8a1c982da01c338a37ab409b2e/code/ghostbuster/symbolic.py#L344-L371) calls `np.percentile(q=0.25)`, and NumPy expects 0 to 100. Those four features are therefore all close to the minimum. The model still scored 0.974, so the mean, median, norm and variance must be doing most of the work.

**The model trained inside the submission.** The smallest member is transductive. The notebook fits a 4,096-token BPE vocabulary on PERSUADE and test essays, starts a 6-layer DeBERTa from random weights, pretrains it with masked language modelling where the test set is counted twice, and then trains it for one epoch on half of the v16 mix plus three copies of the test set, labelled with the average of the two Mistral scores. The hosts' noise becomes part of its vocabulary. Alone it is the weakest member, but its errors come from a completely different place.

### The ensemble

Each model's test scores become ranks from 1 to $n$, and the ranks are averaged with integer repeats as weights. The notebook has the exact counts, 16 votes in total:

![First place final blend as 16 equal slots: two Mistral checkpoints hold six, Ghostbuster three, TF-IDF none](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-18.webp)

Mistral holds 6 of 16 votes, or 37.5%, and Ghostbuster alone weighs as much as one Mistral checkpoint. A TF-IDF model is written in the notebook and commented out. The team set these weights by "public LB and intuition". Rank averaging itself is a few lines, and this toy shows why it helps when two models make different mistakes:

```python
# Illustrative toy, not any team's code: rank averaging two models on different scales.
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

def rank_average(score_lists, weights):
    """AUC only sees order, so blend ranks, not raw scores."""
    ranks = [rankdata(s) / len(s) for s in score_lists]
    return np.average(np.vstack(ranks), axis=0, weights=weights)

y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
llm_logits = np.array([4.1, 2.3, 0.2, -0.5, 0.9, -1.0, -2.2, -3.0])  # unbounded
svm_margin = np.array([0.8, 0.9, 0.4, 0.7, 0.1, 0.5, -0.3, -0.9])    # different scale
blend = rank_average([llm_logits, svm_margin], weights=[0.5, 0.5])
print(roc_auc_score(y, llm_logits), roc_auc_score(y, svm_margin), roc_auc_score(y, blend))
```

```console
0.875 0.9375 0.96875
```

### Evidence, failures and cost

The team published no ablation: no score per datamix version and no gain per ingredient. The nearest thing is a robustness plot Biswas posted in the comments, where a detector is attacked with a growing number of edits per essay. The values below are read off that plot, so treat them as approximate:

| Attack | 16 edits | 32 | 64 | 128 |
|---|---|---|---|---|
| Random character edits | 0.991 | 0.985 | 0.967 | 0.900 |
| Random capitalisation | 0.992 | 0.989 | 0.983 | 0.970 |
| Synonym swaps | 0.988 | 0.982 | 0.972 | 0.955 |

For a team that could not trust its validation score, this was the substitute: when asked why they trusted their models over public TF-IDF notebooks at 0.96, Biswas pointed to data diversity and to attack checks that "didn't observe much performance degradation". A second plot shows the share of missed generated essays per prompt at roughly 2% to 5%, rising to about 8% for two of the 15 prompts. That is the hole-plugging loop made visible.

**What did not work.** Heavy text normalisation (lowercase, ASCII only) gave a Mistral with 0.951 public against 0.969 for the others and was left out. So were TF-IDF, an embedding model and other LLM backbones, of which "mistral performed best".

**Cost.** The winning submission ran for about 6 hours on Kaggle's two GPUs. Each member spent "roughly 50-150 hours".

**Assessment.** The best single model scored 0.984 and the blend 0.9878, so the ensemble is worth 0.004. Comparing teams tells you where the rest comes from. The 12th and 13th teams fine-tuned 7B classifiers too and got 0.642 public and 0.69 private with much smaller training sets. The same model class lands at 0.984 on this mix, so the mix is the solution. Against 2nd place the margin is 0.0044, about the size of the ensemble gain. The best single models of the two teams, Mistral at 0.984 and Xu's DeBERTa at 0.982, are nearly level. The idea transfers directly to abuse and fraud detection, where the attacker's tool is unknown. The part that does not transfer is the transductive one: pseudo-labels, test-set neighbours and a tokenizer fitted on the test only work when you can hold the whole test set in your hands.

## 7. Ranks 2 to 10 in depth

Each solution below covers what the team built, how it worked, what their own ablations say, and an assessment. Where a team published code, the numbers come from the code as well as the writeup, and the places where the two disagree are pointed out.

### 2nd: Guanshuo Xu, pretrain broad, adapt narrow

**What.** Guanshuo Xu ([470395](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470395)) started late and worked solo. DeBERTa on shared data gave "nearly perfect CV but much lower and unstable public LB", so he split the problem in two: first a general machine-text detector, then an expert on machine text that imitates a student. His [MIT-licensed bundle](https://www.kaggle.com/datasets/wowfattie/daigtpretraindata) holds both data sets, the generator scripts, the training code and 22 winner slides.

![Second place in three steps: SlimPajama pretraining at 0.916 public and 0.967 private, student-mimicking adaptation at about 0.94 and 0.98, final ensemble at 0.967 and 0.983](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-9.webp)

**Stage 1, the general model.** Take C4 documents from SlimPajama longer than 2,048 words. Cut a random window: the first 1,024 words are the prompt, the next 1,024 words are the human sample. An LLM continues the same prompt for exactly 1,024 tokens, and that is the generated sample. About 500,000 pairs came out of 15 generators, almost all 7B or smaller (Falcon, Mistral, five OpenLLaMA checkpoints, phi-2, XGen, three Yi models and others).

![Second place pretraining pair redrawn from the slides: one web prefix about a basketball player, continued once by an LLM and once by the original author](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-21.webp)

The pairing matters more than the volume. Both halves share a topic, a prefix and roughly a length, so the classifier cannot win by learning what the text is about. This is the core of his [preprocessing script](https://www.kaggle.com/datasets/wowfattie/daigtpretraindata) (`preprocess_external_chunk1.py`, MIT):

```python
for n, line in enumerate(stream):
    data = json.loads(line)
    words = data['text'].split(' ')
    if len(words) > word_len and data['meta']['redpajama_set_name'] == 'RedPajamaC4':
        start_idx = random.randint(0, len(words) - word_len)
        promt = ' '.join(words[start_idx:start_idx+prompt_word_len])
        text = ' '.join(words[start_idx+prompt_word_len:start_idx+word_len])
        promt_list.append(promt)
        text_list.append(text)
```

`word_len` is the full window and `prompt_word_len` its first half. The random `start_idx` stops the detector from learning what document openings look like. The generation script then calls the model with `min_new_tokens=1024, max_new_tokens=1024, do_sample=True`, so length cannot leak the label either. The price, which he lists on his slides, is that forcing 1,024 tokens lowers the quality of the generated text.

**Stage 2, the expert.** The five hidden prompts depend on source articles, and he could find only one of them. An LLM asked to write about an article it has never seen produces an essay that is too easy to detect. His fix was to LoRA-tune LLMs on real student essays for those prompts, mapping assignment to essay. The recipe is deliberately weak: rank 4, alpha 16, learning rate 1e-4, one epoch, on Mistral-7B and four H2O Llama-2 variants. The tuned model picks up the article's facts from the student essays, and picks up student spelling too. Sampling at temperatures 1.0, 1.1, 1.2 and 1.3 gave 18,480 generated essays, set against 8,870 human ones.

![A real student essay beside an essay from the fine-tuned generator: both misspell words and both cite an article the generator never saw](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-22.webp)

**The classifier** is plain: mean pooling, one linear layer, binary cross-entropy, Adam at 1e-5, one epoch, 768 tokens, on three RTX A6000 cards. Stage 2 simply starts from the stage 1 weights.

**The ablation.** Slide 20 is the cleanest experiment any top team published, because the backbone is held fixed and only the stage 2 data changes:

| Model | Stage 2 data | Public | Private |
|---|---|---|---|
| (1) DeBERTa-v3-large, seed 1 | student-mimicking | 0.9414 | 0.9819 |
| (2) DeBERTa-v3-large, seed 2 | student-mimicking | 0.9320 | 0.9804 |
| (3) DeBERTa-large | student-mimicking | 0.9388 | 0.9786 |
| (4) DeBERTa-v3-large, seed 1 | DAIGT V4 | 0.9441 | 0.9490 |
| (5) DeBERTa-v3-large, seed 2 | DAIGT V4 | 0.9378 | 0.9372 |
| (6) DeBERTa-large | DAIGT V4 | 0.9052 | 0.9283 |
| (1) + (2) + (3) | | 0.9431 | 0.9818 |
| All six | | 0.9672 | 0.9834 |

![Slide 20 as grouped bars: student-mimicking data gives 0.979 to 0.982 private, DAIGT V4 data 0.928 to 0.949, while public scores barely separate them](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-20.webp)

Read rows 1 and 4 together. Same model, same seed, same pretraining: the DAIGT V4 version looks *better* on public (0.9441 against 0.9414) and is 0.033 *worse* on private. Anyone choosing by leaderboard would have picked the wrong data. The three-model average (0.9818) also adds nothing over its best member (0.9819), so the ensemble is there for safety. Adding the three V4 models lifts public by 0.024 and private by only 0.0016. Two further slides show bars without value labels; read off the chart, private AUC climbs from about 0.969 for DeBERTa-v3-xsmall to 0.982 for large.

**What did not work.** Blending with a TF-IDF kernel that scored 0.961 public gave his best public score and a lower private one, and he did not select it. Be careful with his [public inference notebook](https://www.kaggle.com/code/wowfattie/daigt-2nd-place): version 57 still contains a 0.625 to 0.375 rank blend with TF-IDF, so it is probably not the winning submission.

**Assessment.** Stage 1 alone scored 0.916 public and 0.967 private, which would have placed 7th. Stage 2 added about 0.015 private, and the last three models 0.0016. So most of the score is general web-text forensics, and the jump from gold to 2nd is the student imitator. The approach transfers well to any detection task with an unknown attacker, because each stage has a clear job. Its fragile part is stage 2, which needs real samples of the target domain. Compared with the winners, he reached within 0.0045 of them with DeBERTa only, no 7B classifier and no hand-built mix, which makes this the best value for effort in the top 5.

### 3rd: nlp team, one controlled failure and one success

**What.** Yevhenii Maslov's team published a writeup ([470333](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470333)), a [repository](https://github.com/yevmaslov/LLM-DAIGT-3rd-place-solution) with a model summary and slides, and the [inference notebook](https://www.kaggle.com/code/evgeniimaslov2/llm-daig-3rd-place-solution). Together they document two opposite data strategies trained by the same people on the same backbone.

**Route one: mine the hard cases.** They wrote about 200k rewrites of PERSUADE essays, then started from a small public set and repeated one loop: score the pool, add the 500 human and 500 generated samples with the largest error, retrain. Every fourth round they checked the leaderboard, and they stopped when it stalled. The result was 11k essays that scored 0.927 public, against 0.78 for training on the whole pool.

**Route two: cover many generators.** They continued filtered Pile and SlimPajama text with 38 LLMs, using a prompt of the first 60 to 150 words. Four sampling settings were drawn per batch, two moderate (temperature 0.8 to 1.0 with top-p) and two hot (1.2 to 1.5 with min-p). DeBERTa-v3-large trained on this at only 256 tokens but read 1,512 tokens at inference. Each epoch took a fresh random crop of every document, worth about 0.002 AUC.

![Third place as a slope chart: hard-example mining went from 0.927 public to 0.845 private, while DeBERTa on a million web-text continuations went from 0.956 to 0.967](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-10.webp)

**The ablation.** These rows come from the model summary in the repository:

| Experiment | Data | Train time | Public | Private |
|---|---|---|---|---|
| exp184, best mined model | 11k essays | 30 min | 0.9129 | 0.8469 |
| exp475 | 500k continuations | 510 min | 0.9452 | 0.9534 |
| exp489 | 1.04M continuations | 1,050 min | 0.9564 | 0.9675 |
| exp500 | 1.14M continuations | 1,260 min | 0.9504 | 0.9613 |
| exp492, exp489 tuned on 11k | + mined essays | 15 min | 0.9568 | 0.9625 |
| exp510, same, other seed | + mined essays | 15 min | 0.9591 | 0.9654 |

Three readings. Doubling the web data from 500k to 1.04M bought 0.014 private, and the next step to 1.14M bought nothing. Fine-tuning the broad model on the mined essays raised public and cut private in both seeds. That is the reverse of what 2nd place saw from adaptation, and the difference is the data: Xu adapted on newly generated student-like essays, this team on examples selected through the leaderboard. Finally, ensembling eight web-text models gave 0.9679, barely above the single exp489.

**The blend.** The notebook's rule is unusual, so here it is as pseudocode (the repository carries no licence, so this is a paraphrase):

```python
# essay = mean of 4 hard-mined DeBERTas; web = weighted mean of 8 web-text DeBERTas
if essay < 0.1 or essay > 0.9:          # the mined models are sure
    s = 0.3 * essay + 0.7 * tfidf
else:                                   # the mined models are unsure: ignore them
    s = tfidf
final = 0.85 * s + 0.15 * web
```

![Effective blend weights: TF-IDF holds 85 percent when the hard-mined gate is unsure and 59.5 percent when it is confident](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-23.webp)

Multiply it out and TF-IDF carries 59.5% to 85% of the raw score. The strongest single models, the web-text DeBERTas, get 15%. TF-IDF earned part of that through pseudo-labels: up to 1,000 confident test essays (probability under 0.01 or over 0.99) labelled by the mined ensemble lifted it from 0.893 to 0.927 private with public unchanged.

Two smaller parts complete the pipeline. A T5 deobfuscator repaired only texts with more than 15 errors, and lifted one mined model from 0.837 to 0.842 private. A UMAP step then compared each uncertain essay with its neighbours and rescaled its score. The writeup says the multiplier was clipped to 0.9 to 1.1, while the notebook and the model summary say 0.75 to 1.25. The team reports only that it helped "slightly".

**What they missed.** Re-optimising the final layer of exp489 directly for AUC, using Optuna on the embeddings of 10k samples, gave a *single model* at **0.9768 private**. That beats the submitted 0.9750 and runs in about 20 minutes instead of 7 hours. They rejected it because public did not improve (0.9570).

**Assessment.** The gain came from the million continuations, and almost everything stacked on top was worth less than 0.008 combined. A production team should ship exp489 with its tuned head and stop. The blend is fragile because its largest weight sits on a TF-IDF model whose vocabulary comes from the test set. The transferable result is the experiment itself: on the same architecture, the ensemble trained on leaderboard-selected data dropped 0.069 from public to private, while the web-text ensemble gained 0.008.

### 4th: Ertugrul & Chase, a stack of different readers

**What.** Ertugrul Demir and Chase Bowers ([470179](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470179), Chase's part in [471934](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471934) and in a longer [Notion article](https://chase-bowers.notion.site/chase-bowers/Softmax-Sleuthing-Refinement-via-Pseudo-Labels-073105e20953455c888d489dd8e72514)) combined four models that read an essay in four unrelated ways. The writeup reads like a parallel blend in which DeBERTa settles the uncertain rows. The [published notebook](https://www.kaggle.com/code/chasembowers/4th-place-solution) shows a chain instead, with DeBERTa at a fixed 0.4 weight on every row.

![Fourth place as a stack: a running log-odds score passes from TF-IDF to Mistral features to a Longformer, then DeBERTa joins at a fixed 0.4 weight](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-35.webp)

**Reader 1: TF-IDF on a test-trained tokenizer.** In November Ertugrul [shared the trick](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/458522) that half the field then used: train a [BPE tokenizer](/blog/machine-learning/large-language-model/bpe-tokenizer) on the hidden test essays. Common words stay whole and corrupted words break into odd fragments, so noise becomes visible to the model. N-grams of length 3 to 7 over those tokens feed Naive Bayes, SGD, LightGBM and CatBoost. Random character insertions and replacements went into 30% of the generated training essays, and three of the DAIGT V2 prompts were dropped.

**Reader 2: Mistral-7B as a measuring instrument.** Chase ran a frozen 4-bit Mistral over the first 800 tokens and reduced each essay to 35 numbers. Two ideas are his own. *Global probability* throws every softmax entry of every position into one bag and takes quantiles, which describes how peaked the model's predictions are. *Implied temperature* asks: if Mistral had written this token, what sampling temperature would best explain it? For a grid of candidate temperatures it computes the probability of the observed token, normalises, and takes the expected temperature.

![Single-feature AUC on 652 local essays: the 10th percentile of global log-probability reaches 0.993 while Fast-DetectGPT curvature reaches 0.803](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-25.webp)

On 652 local essays the 10th percentile of global log-probability alone separated the classes at 0.993, against 0.971 for perplexity and 0.803 for the analytic curvature of [Fast-DetectGPT](https://arxiv.org/abs/2310.05130). Treat these as rankings of features, nothing more. Asked whether they held on the leaderboard, Chase answered that he had no leaderboard score per feature.

**The clever joint: a pseudo-regressor.** The four readers are not simply averaged. The TF-IDF model scores the test essays, and those scores become *labels*. A regressor is then fitted on the test essays' Mistral features to predict them, and predicts the same rows:

```python
# paraphrase of the notebook's cells 31 to 34; all values are log-odds until the last line
mistral_view = fit_predict(mistral_features_test, target=tfidf_logodds)
a = (1.1 * mistral_view + tfidf_logodds) / 2.1
source_view = fit_predict(longformer_features_test, target=a)
b = 0.8 * a + 0.2 * source_view
final = 0.6 * sigmoid(b) + 0.4 * deberta
```

The regressor can only reproduce the part of the TF-IDF opinion that Mistral's statistics can explain. Where TF-IDF fires on a quirk of vocabulary, the regressor disagrees and pulls the score back. It is a denoiser that needs no labels. The third reader repeats the trick with a Longformer trained to predict which *source dataset* a text came from.

![One illustrative essay through the stack: 0.768 after TF-IDF, 0.790 after the two regressors, and a final score between 0.494 and 0.854 depending on DeBERTa](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-24.webp)

**Reader 4: DeBERTa-v3-large** on about 700k public rows, one epoch at 1,024 tokens, batch 4, most early layers frozen, about 30 hours on one consumer card. LoRA "didn't go well".

**What did not work.** Perplexity from an instruct Mistral was good locally and failed on the hidden set. Simulating typos with neighbouring keyboard keys was wrong too, since the hosts' noise turned out to be uniformly random characters. The team did not publish a leaderboard score for any single component, so the value of each reader is unknown.

**Assessment.** Public 3 to private 4 at **0.973915**: the only team in the public top 5 that stayed there. The lasting idea is the pseudo-regressor, which costs minutes and works wherever two feature views of the same unlabelled data exist. The weakness is its anchor. All three stacked stages inherit the TF-IDF opinion, so a systematic TF-IDF error survives, and only the 0.4 DeBERTa share can overrule it. The weights were set by "common sense", and that was a defensible choice, since every validation score was perfect. It was also the only top-5 entry without a large generated corpus of its own.

### 5th: Linguistic Ninjas, distil the teacher on the test set

**What.** James Day's team ([470093](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470093)) published the widest data documentation of the top 10, with a [repository](https://github.com/jday96314/AiContentDetection), a [4.3 GB dataset](https://www.kaggle.com/datasets/jsday96/ai-content-detection) and the [adaptation notebook](https://www.kaggle.com/jsday96/multi-context-students/). They had also already moved the whole field with the earlier thread ["0.963 with BERT"](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/465882). Their final step is the most original in the top 20: a strong detector labels the test essays, and small students learn from those labels on the test text itself.

**The data.** Four pools feed the detectors:

| Pool | Human | Generated |
|---|---|---|
| PERSUADE-style essays | 25,996 | 327,268 |
| Pile completions | 512,371 | 512,371 |
| SlimPajama completions | 233,146 | 233,146 |
| Tricky Crawl | 125,192 | 0 |

(The rows sum to 1.97M, while the writeup's title says 1.7M training examples. The team does not reconcile the two.) Two dozen model and size combinations wrote the completions, from Falcon-7B to Llama-2-70B. Each vLLM request drew its own sampling settings: top-p from 0.5 to 1, top-k off, 20 or 40, a frequency penalty from 0 to 0.5, and a temperature that was uniform from 0 to 2 at first. Then they looked at where detectors failed, found it was near temperature 1, and drew the last 15% of the data from a narrow band around 1. That is a cheap, clean version of the winners' hole-plugging.

Two pools deserve a closer look. *Tricky Crawl* is 125k human web texts that an early detector had wrongly called generated, so it teaches the model what odd human writing looks like. The *adversarial essays* are the opposite. An LLM writes 30 tokens at a time and keeps them only if one of 17 victim classifiers still believes the text is human. After repeated failures it deletes a few characters and tries again. This cost about 100 times the compute of a normal essay, so only 12k exist.

**The adaptation step.** The teacher is one DeBERTa-v3-large and two Mamba-790m models at 1,024 tokens. It gives every test essay a soft score. Two students that read only 128 or 256 *characters* are then trained for 5 epochs on random crops of the test essays to match those scores with a squared error, with the embeddings and the first quarter of the encoder frozen. At prediction time each student slides over the essay with a stride of half a window, the chunk scores are averaged, and the students are mixed 0.6 to 0.4.

![Fifth place as a four-frame strip: a 1.7M-row teacher soft-labels test essays, essays are cut into 128 and 256 character chunks, students learn the teacher's scores on those chunks, overlapping chunk predictions are averaged](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-12.webp)

The repository has no licence, so here is the student update as our own pseudocode:

```python
for epoch in range(5):
    for essay, teacher_score in test_set:             # no human label anywhere
        start = randint(0, len(essay) - window)       # window = 128 or 256 characters
        crop = essay[start : start + window]
        p = softmax(student(crop))[1]
        loss = (p - teacher_score) ** 2               # whole-essay score, tiny crop
```

Line by line: a new crop is drawn every time an essay comes up, so one essay yields hundreds of training views. The target is the score of the *whole* essay, so the student has to find evidence in any 128 characters, including the noisy ones. The teacher's mistakes on single essays tend to average out, because a student cannot memorise an essay from a fragment that changes each time.

Why such short windows? Comments in the training script record the local AUROC by crop length. On held-out PERSUADE prompts it runs 0.806 at 64 characters, 0.910 at 128, 0.958 at 256 and 0.980 at 512.

![Local AUROC of the short-crop models by crop length, from 0.806 at 64 characters to 0.980 at 512, with the used lengths 128 and 256 highlighted](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-27.webp)

Taken alone the short models are clearly weaker, and the team says short context alone failed. They win only after distillation, because averaging dozens of chunks recovers the length.

**The ablation.** The writeup is honest about what the team left on the table:

| System | Private |
|---|---|
| Mamba models alone | about 0.957 |
| DeBERTa teacher alone | 0.970 |
| Students, teacher with Mamba (selected) | 0.972 |
| One DeBERTa on the students' data mix, no adaptation | 0.976 |
| Students, teacher without Mamba | 0.977 |

![Fifth place by variant: distillation adds 0.007 over the DeBERTa teacher, keeping Mamba in the teacher costs 0.005](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-26.webp)

Distillation from the DeBERTa teacher added 0.007. Adding Mamba to the teacher for diversity took 0.005 back and cost them 3rd place (0.975). The fourth row is the uncomfortable one: a single plain DeBERTa trained on a different *mix* of the same pools (62% Pile, 32% SlimPajama, 5% Tricky Crawl, 1% essays, against 99% Pile for the teacher) reached 0.976 with no adaptation at all.

**What did not work.** Training on PERSUADE-style essays alone gave 0.75 to 0.80 public. In the Pile runs 1% of essays stabilised training, and above 5% to 10% they became, in Day's words, "very poisonous". Blending with TF-IDF looked good on public and was "wrecked" in the shake-up. Repeated rounds of pseudo-labelling had large variance.

**Assessment.** Public 22 to private 5 at **0.972147**. The distillation is elegant, cheap and works on any fixed unlabelled test set, but the 0.976 row says that the data mix was worth about as much. If you can afford one lesson from this team, take the per-request sampling and the check for where the detector fails, since both cost nothing. In a live system, where the test set never holds still, the distillation step would have to be rerun on each batch, and its gain would need to be measured again.

### 6th: Davide Cozzolino, model only the human side

**What.** A multimedia-forensics researcher who spent "only four or five days" ([471831](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471831)) built an anomaly detector for *human* text. No generated essay is used to fit it. The [MIT repository](https://github.com/davin11/entropy-based-text-detector) contains two short scripts and a [three-page report](https://github.com/davin11/entropy-based-text-detector/blob/main/Documentation.pdf).

**How.** Microsoft's Phi-2, frozen, reads each essay once. At every position it gives two numbers: the **entropy** of its prediction (how unsure it was) and the **surprisal** of the actual next token (how unexpected the student's choice was). The whole feature extractor fits in one function from [`train.py`](https://github.com/davin11/entropy-based-text-detector/blob/c2f3d555283376ff3574ca3ac28fcbc8dec389f1/train.py#L11-L28):

```python
def compute_entropy(input_ids, logits, attention_mask, token_type_ids=None):
    with torch.no_grad():
        logits = torch.log_softmax(logits.float(), dim=-1)

        tokens = input_ids[:, 1:]
        attention_mask = attention_mask[:, 1:]

        entD = torch.sum(logits * torch.exp(logits), dim=-1)[:, 1:]
        entL = torch.gather(logits[:, :-1, :], dim=-1, index = tokens[:,:,None])[:,:,0]

        entD = -torch.where(attention_mask!=0, entD, np.nan)
        entL = -torch.where(attention_mask!=0, entL, np.nan)

    return entD, entL
```

`entD` sums probability times log-probability over the vocabulary, which is the negative entropy. `entL` picks out the log-probability of the token that really came next, and the `[:, :-1]` shift lines up each prediction with the token it predicts. Padding becomes NaN so the statistics skip it. The author then keeps five numbers per essay, chosen from 38 candidates by single-feature AUC on DAIGT V2: median entropy, median surprisal, characters per token, standard deviation of surprisal and the 5th percentile of entropy.

The classifier is three lines. Features are standardised with the mean and deviation of the **human** essays in `train.csv`, an RBF One-Class SVM with `nu=0.05` is fitted on them, and the submission is the negated decision function, so "far from human" means generated.

![Sixth place on a feature plane: human essays cluster inside a One-Class SVM boundary drawn only from human text, generated essays fall outside; 3 features scored 0.902 private, 5 features 0.968](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-13.webp)

**The ablation.** He made so few submissions that his report lists them all:

| Features | Public | Private |
|---|---|---|
| 7 | 0.747 | 0.627 |
| 2 | 0.767 | 0.662 |
| 4 | 0.767 | 0.693 |
| 4 | 0.790 | 0.747 |
| 2: median surprisal, characters per token | 0.820 | 0.709 |
| 3: adds median entropy | 0.873 | 0.902 |
| 5: adds surprisal deviation, low entropy percentile | 0.873 | 0.969 |

![Sixth place submission log: private AUC jumps from 0.709 to 0.902 to 0.969 while public barely moves on the last step](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-29.webp)

The last step is the whole competition in two rows. Public moved by 0.0005 and private by 0.067. (His table prints 0.968132 for the final row, while the leaderboard says 0.969132.) The first row matters as well: seven features scored worst of all, so the *choice* of features decided everything, and asked why these five, he answered: "I do not know why these 5 features are better than others."

**Why it fit.** His forensic experience says that "training exclusively on real data leads to better generalization". The human side was a stable public corpus. The generated side was what nobody could see, and a one-class model cannot overfit a generator it has never met.

**Cost.** Feature extraction took 18 minutes for 1,378 essays on a P100, and training the SVM a few minutes.

**Assessment.** Public 2,995 to private 6 at **0.969132**, the biggest climb in the top 10, from two short scripts. This is the best ratio of score to effort in the competition and the method to copy when you have no attack samples. Keep two cautions in mind. The features were *selected* with labelled generated essays, so the method is not fully blind to generators. And the earlier rows, between 0.63 and 0.75 with the same recipe, show how much the result depends on a selection the author could not explain. As a robustness anchor beside a trained detector it is excellent. As the only detector it is a gamble.

### 7th: Hao Mei, make a base model sit the exam

**What.** In his first competition, Hao Mei ([470643](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470643), [Apache-2.0 code](https://github.com/Tailen/Kaggle-Detect-AI-Generated-Text-7th-Solution)) distrusted TF-IDF from the start. He called his "magic sauce" using "only non-instruction-tuned models to generate data", and later presented the work as a [CMU poster](https://kilthub.cmu.edu/articles/poster/Detecting_AI-Generated_Essays_with_Synthetic_Data_Generation_and_Two-Stage_Fine-tuning/26128867/1).

**The key trick.** The few generated essays provided by the hosts did not read like ChatGPT answers, and he had read that instruction tuning makes a model's outputs collapse towards one style. A base model has no such style, but it also takes no instructions. It only continues text. So he wrote a document whose natural continuation is a student essay:

```console
(100 points) [essay instruction] Your text should be around 500 words.

Name: [random name]   Grade: [grade]   Date: [random date]
[essay title]
[one real PERSUADE essay]

Name: [another name, same gender]   Grade: [same grade]   Date: [same date]
[essay title]
```

![Seventh place's fake exam sheet: a real student essay under a header, then a new header with an illustrative name that a base model continues as if it were the next student](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-14.webp)

The most likely next text is the paper of the next student in the class. Each real essay seeded ten generations, which were then filtered by embedding similarity and edit distance to the seed, by length and by repetition. That gave 25k essays from Falcon-7B, Mistral-7B and Llama-2-7B.

**The broad half.** The other half was about 400k SlimPajama continuations from ten-word seeds. His [generation script](https://github.com/Tailen/Kaggle-Detect-AI-Generated-Text-7th-Solution/blob/642e8f762c6c3e32c22fdc0180452a6a55ec43bc/datasets/slimpajama/generate_offline.py#L11-L30) sweeps a fixed grid instead of sampling at random:

```python
temperature = [0.9, 1.1]
top_p = [0.8, 0.85, 0.90, 0.95, 0.98]
frequency_penalty = [0.15, 0.3]
param_tuples = [
    (t, p, f) for t in temperature for p in top_p for f in frequency_penalty
]
llm = LLM(model="HuggingFaceH4/zephyr-7b-beta", max_model_len=2048)
for i, df in enumerate(df_batches):
    if i >= 30 and i < 50:
        t, p, f = param_tuples[i - 30]
        sampling_params = SamplingParams(
            temperature=t, top_p=p, frequency_penalty=f, max_tokens=2000
        )
        outputs = llm.generate(df["seed"].to_list(), sampling_params, use_tqdm=True)
```

The grid gives 20 settings, one per batch of seeds. Look at the model name, though. Zephyr-7b-beta is a chat-tuned model, and the repository's essay builder also merges Claude Instant and Llama chat sets. The repository does not say whether those reached the final model, so read "only non-instruction-tuned models" as the author's description, not something the code confirms.

**The classifier** is one DeBERTa-v3-large, trained at 512 tokens and run at 1,024, about 8 hours on an RTX 3090.

**The ablation:**

| Model | Data | Public | Private |
|---|---|---|---|
| v3-base, 512 | PERSUADE-style only | 0.869 | 0.875 |
| v3-base, 512 | + SlimPajama | 0.921 | 0.920 |
| v3-base, 1,024 | + SlimPajama | 0.910 | 0.901 |
| **v3-large, 512** | + SlimPajama | **0.942** | **0.965** |
| v3-large, 1,024 | + SlimPajama | 0.922 | 0.957 |
| v3-large, 512, TF-IDF tie-break | + SlimPajama | 0.942 | 0.965 |

![Seventh place ablation: web text and the larger model each add 0.045 private, and training at 1,024 tokens hurts](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-28.webp)

Broad web text and the larger backbone each added 0.045 private. Longer training length hurt both models. James Day, who trained at 1,024 successfully, suggested in the comments that the difference may be a changed position-embedding setting, so treat this row as a possible configuration problem and not a law about length. The last row is identical to the fourth. The public notebook suggests why: it computes the TF-IDF replacement for uncertain essays and then writes the untouched DeBERTa scores to the submission file.

**What did not work.** Sentence-block embeddings into an LSTM (0.763), the same on differences between blocks (0.685), masked-language-model pretraining on the test set (0.689) and sliding-window averaging (0.929).

**Assessment.** Public 2,357 to private 7 at **0.965133**, with one model and one gaming GPU. His ablation is the best evidence in the competition that broad web text matters even when the target is student essays: the exam-sheet essays alone reach only 0.875. The exam sheet is a trick worth remembering whenever you need realistic, imperfect human-style text. Compared with 2nd place, who fine-tuned generators to the same end, it needs no training. The missing piece is the ablation he did not run, exam-sheet essays against ordinary instruction-tuned ones on top of the same web text, so the value of the "magic sauce" itself is unproven.

### 8th: Abdullah Meda, eleven numbers from a frozen GPT-2

**What.** Abdullah Meda ([470224](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470224), [notebook](https://www.kaggle.com/code/abdullahmeda/8th-lb-solution-ppl-gltr-features), and an [MIT demo](https://huggingface.co/spaces/abdullahmeda/detect-ai-text)) took features from 2019 to 2023 detection papers, computed them with a frozen GPT-2 and gave them to boosted trees. A submission took about 10 minutes.

**How.** Seven features measure **perplexity**: of the whole text, of sentences (maximum, mean, deviation) and of the running text after each token (the same three). Four features come from [GLTR](https://arxiv.org/pdf/1906.04043.pdf): how many tokens of the essay were in GPT-2's top 10 guesses, ranks 10 to 99, 100 to 999, and beyond. This is the core of the [demo's code](https://huggingface.co/spaces/abdullahmeda/detect-ai-text/blob/d182f2852e6de8824fb6b3c1daa3cd651ebd11d3/app.py#L54-L72):

```python
all_probs = torch.softmax(shift_logits, dim=-1)
sorted_ids = torch.argsort(all_probs, dim=-1, descending=True)
expanded_tokens = shift_target.unsqueeze(-1).expand_as(sorted_ids)
indices = torch.where(sorted_ids == expanded_tokens)
rank = indices[-1]
counter = [
    rank < 10,
    (rank >= 10) & (rank < 100),
    (rank >= 100) & (rank < 1000),
    rank >= 1000
]
counter = [c.long().sum(-1).item() for c in counter]
```

For each position the vocabulary is sorted by probability, `torch.where` finds where the real token sits in that order, and the last line counts how many tokens fall in each bucket. These are raw counts, so they also carry the length of the essay.

![Eighth place: tokens coloured by GPT-2 rank bucket (illustrative), and the private AUC staircase from 0.506 on 44k rows to 0.956 with 800k rows, GLTR features and GPT-2 large](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-15.webp)

**The ablation** is the most instructive in the top 10, because the features stay fixed while the data grows:

| Training rows | Features | GPT-2 | Public | Private |
|---|---|---|---|---|
| 44k | perplexity | small | 0.674 | 0.506 |
| 44k | GLTR | small | 0.637 | 0.445 |
| 44k | both | small | 0.661 | 0.465 |
| 800k | perplexity | small | 0.800 | 0.656 |
| 800k | GLTR | small | 0.910 | 0.918 |
| 800k | both | small | 0.923 | 0.926 |
| 800k | both | medium | 0.932 | 0.953 |
| 800k | both | large | 0.938 | 0.956 |

With 44k essay rows the detector is *worse than a coin* on private. With 800k rows from a broad public corpus the same eleven numbers reach 0.926, a gain of 0.461 from data alone. Even a tiny model on frozen features needs to see many generators. GLTR counts beat perplexity by 0.262 at that size, a plausible result of the hosts' noise: one corrupted word can blow up an average perplexity, while a rank count moves by one. (That reading is ours, not his.)

![Eighth place: fine-tuned RoBERTa scored 0.98 in cross-validation and 0.674 private, against 0.956 for the frozen features](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-30.webp)

**What did not work.** Fine-tuning RoBERTa detectors on the same 800k rows gave about 0.98 in cross-validation and 0.674 private. So the data was not enough on its own either. A flexible model found the shortcuts in it, and eleven numbers could not. Test-fitted tokenizers, the T5 deobfuscator, spell checking and readability scores all lowered his results. His best unselected submission, an equal blend with a public TF-IDF model, scored 0.964, which would still have been 8th.

**Assessment.** Public 1,031 to private 8 at **0.956501**. The method is small, quick and explainable, and it is the natural baseline for a new detection problem. Beside 6th place it is a useful comparison: both freeze a language model and summarise its surprise. Cozzolino's five numbers from Phi-2, fitted on about 1,400 human essays, beat Meda's 33 features from three GPT-2 sizes trained on 800k rows by 0.013. A better reader and a human-only boundary were worth more than a large labelled corpus.

### 9th: LLMLab, public first, private ninth

**What.** Darragh, David Austin and Dieter ([470255](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470255)) led the public board at 0.990 with a TF-IDF-heavy blend beside three transformers. They published no code ("there is too much work going on in there"), and a promised notebook on deobfuscation could not be found.

**How.** Darragh gave the weights in the comments:

| Weight | Model | Training data |
|---|---|---|
| 20% | DeBERTa-v3-large | 160k generated, 110k human, built up over time |
| 10% | RoBERTa-large | the same |
| 10% | DeBERTa-v3-large | the same plus about 500k SlimPajama continuations |
| about 60% | TF-IDF classifiers | not detailed |

The generated text came from open models between 7B and 70B plus commercial APIs, "with a wide variation of temperature and top_p", through essay writing, paraphrasing and completion prompts.

![Ninth place's blend as one bar: about 60 percent TF-IDF, 40 percent transformers; deobfuscation gave plus 0.006 public and minus 0.001 private](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-16.webp)

**Two extras.** A statistical, partly reverse-engineered **deobfuscation** pipeline repaired systematic corruption, such as one letter replaced by another through a whole text. It gave +0.006 public and -0.001 private. A **cluster** step used the observation that "pairs of texts of a high enough similarity are almost always both LLM generated", and was worth about 0.001. That second idea is sound: humans rarely write near-duplicates, while a model sampled twice on one prompt often does.

David Austin's advice on noise is the most careful in the forum. *Remove* systematic mistakes, because they can be identified and fixed in both train and test. *Inject* random mistakes, because their distribution may differ between the two.

**What the numbers say.** Their best single transformer scored 0.96 public and 0.915 private. The full blend reached 0.947710 private, so the blend added about 0.03 on both boards. The 0.990 submission used models trained on public-script data. Their best private score came from another submission, trained on their own data, that looked worse on public. "Just as well we did that."

**Assessment.** Public 1 to private 9. The team that could best read the public board still kept a submission it believed in, and that saved the gold medal. The TF-IDF share explains part of the fall, but not all of it. Third place had an equal or larger TF-IDF share and finished at 0.975, because the transformers beside it had learned from about a million continuations (0.967 private alone, against 0.915 here).

![TF-IDF share of the blend against private AUC: at 60 to 100 percent share the private score spans 0.943 to 0.975](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-33.webp)

### 10th: IC2, no writeup

IC2 climbed from public 1,880 to private 10 (0.947353) with 36 entries and published nothing we could find: no thread, notebook or repository. The method is unknown.

## 8. Ranks 11 to 20

![Ranks 11 to 14, public against private for every published component: the RefinedWeb DeBERTa and the untuned OpenAI detector rose, everything else fell](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-31.webp)

### 11th: Data Driven Poets, the best pure TF-IDF

This team has no Kaggle thread, but it did publish [slides](https://teitlax.github.io/kaggle_llm/) and, in 2025, [code](https://github.com/teitlax/kaggle_llm-detect-ai-generated-text). With an 8 GB GPU and no API budget they stayed on the CPU: a submission "executes in just 2 minutes".

The base is the public recipe, a BPE tokenizer built at submission time, 3 to 5 token n-grams, and a vote of Naive Bayes, SGD, LightGBM and CatBoost on DAIGT V2. Two additions set it apart. An **adversarial filter** trains a classifier to tell training rows from test rows and keeps only training rows with more than a 0.15 probability of being test. Then test rows scored above 0.9 or below 0.1 come back as **pseudo-labels**.

**Assessment.** Public 1,033 to private 11 at 0.944266, with nothing but TF-IDF, about 0.05 above public TF-IDF notebooks that private scored near 0.89. The filter does with 20 lines what others did by hand, dropping data that does not look like the test. The team published no ablation, so the split between the two additions is unknown. They called deobfuscation "a distraction".

### 12th: Uesugi Erii, the clean web-pair experiment

Uesugi Erii ([470396](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470396)) built 820k RefinedWeb rows. Human texts entered the pool only if their embedding similarity to it was below 0.7, LLMs continued a random prefix, and both classes were cut to the same random length so that length could not leak the label. His DeBERTa alone scored 0.896 public and 0.899 private, one of the few components that did not fall. The final blend was 0.85 TF-IDF to 0.15 DeBERTa. **Assessment:** the data was well designed, but it came mostly from Mistral and Llama 2, and two families are not coverage. Compare 3rd place, where 38 generators took a similar model to 0.967.

### 13th: RB, transformers against her own TF-IDF

RB ([470593](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470593)) blended DeBERTa-xlarge, DeBERTa-v3-large and RoBERTa-large on about 45k rows, mostly DAIGT V4. She submitted the blend with and without TF-IDF. With it: 0.970 public, 0.927 private. Without: 0.957 public, 0.938 private. **Assessment:** this is the neatest controlled test of test-fitted TF-IDF in the competition, and it cost 0.011. Keeping a submission that "would have been about rank 2000" on public took discipline, and it was worth a gold medal.

### 14th: takaito, a 2019 detector as a feature

takaito ([470193](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470193)) ran the untuned `roberta-large-openai-detector`, built for GPT-2, on the first and last 512 tokens of each essay. Alone it scored 0.813 public and 0.839 private. As two features beside TF-IDF in boosted trees it reached 0.930, and per-prompt pseudo-labels (top 10% as generated, bottom 7.5% as human) with some tuning took the final to 0.937. **Assessment:** fine-tuning the detector overfitted, freezing it helped, the same pattern as 6th and 8th.

### 18th and 19th

**18th, ai galvatron** ([470061](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470061)) trained a small model on 10% of the public data, kept the examples it got most wrong in the rest, and mixed them evenly with PERSUADE. Mistral and Llama 7B classifiers trained on that got 60% of the blend and TF-IDF 40%. Everything was "hastily trained" on the last day. **Assessment:** hard-example selection failed for 3rd place when the leaderboard decided when to stop, and here, with no such feedback, it was good enough for the last gold medal.

**19th, Darek Kłeczek** ([470181](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470181)), author of the DAIGT datasets, blended for robustness: three TF-IDF learners, a readability ranking, DeBERTa-v3-large and a Mistral-7B QLoRA, at weights he does not report. **Assessment:** he "never found CV/LB correlation", even as the person who knew the data best, and finished one place below gold.

**No writeup:** 15th FakeDetectLab, 16th 冲冲冲！, 17th Magus and 20th Shimataro.

## 9. Every other writeup

The writeups tab plus a scan of all 614 forum topics turned up **41 team writeups: 14 in the top 20 and 27 below it, all covered** (one sentence each here, every link in References). Five more "solution" posts were only links, demos or reactions.

**Public TF-IDF notebooks, tweaked.** [21st Secret Sauce](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470148): BPE TF-IDF, DistilRoBERTa and iterative pseudo-labels, 0.986 public, selected 0.932 private (best unselected 0.957). [23rd SprAut23333](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470153): SentencePiece TF-IDF into five learners plus DistilRoBERTa, 0.927 private. [25th Junrui Wang](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470134): typo correction, BPE TF-IDF, LoRA Mistral-7B on hard samples, 0.927. [34th ML@Berkeley](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470353): public voting ensemble plus a random forest and external abstracts, 0.92. [42nd Jie Wu](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470290): public 0.963 TF-IDF blended with an LSTM-Transformer-CNN, DistilRoBERTa and the unsupervised baseline, 0.918. [98th crayola](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470178): about 75% TF-IDF plus fastText and DistilBERT, 0.970 public, 0.909 private. [113th by its title (107th on the API), rei endo](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470460) re-ranked TF-IDF within predicted prompts, 0.907 to 0.909. [121st Zhecheng Li](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471050): TF-IDF only, best private 0.929. [55th Kirderf](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470208), [74th Vignesh](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470237) and [373rd Yuekai Xu](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470075) reweighted public notebooks (74th added Levenshtein correction and climbed from public 1,130).

**Transformers in the blend.** [24th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470077): DeBERTa-v3-large on over 600k essays at 0.35 weight beside TF-IDF, 0.927 private. [29th ACEs](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470256): DeBERTa-v3-large on 900k rows at 1,024 tokens plus TF-IDF, DistilRoBERTa and an LSTM-Transformer-CNN. [191st Murat Cihan Sorkun](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470306): a 15-model rank-and-probability blend whose final submission landed one minute late. [283rd](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470449): an unselected run with nlpaug keyboard typos on generated essays scored 0.935 private, gold-zone level.

**Efficiency track (CPU only).** All five efficiency writeups trimmed the public BPE TF-IDF notebook: [1st Kelvin](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471898) gained from curated student essays, [2nd Zaakcii Ru](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471201) dropped CatBoost (0.917 private), [3rd Beat TFIDF](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471216) (team overview [here](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471309)) ran in 8 minutes, [4th SuperFei](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471788) cut 2 hours to 15 minutes, [5th Neko](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471980) kept 10 DAIGT V2 sources, and [7th yellowleaf](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/479428) lost private score by removing the boosted trees.

**Post-mortems of the fall.** [Public 16th to 2,254th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470198): character n-grams up to 29 pushed public from 0.956 to 0.974, then collapsed. [Public 11th to 2,797th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470135): training data tuned to the public board. [Public 21st to 1,940th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470219) logged each hypothesis's public and private delta. [364th, batprem](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470122), author of the most-forked TF-IDF notebooks, overfit to 0.963 public. [130th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470086) found CatBoost the least overfit learner; [1620th Rushali Grandhe](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470197) added DeBERTa predictions and readability features to TF-IDF.

## 10. What the forum taught everyone

![Public rank against private rank on a log scale: TF-IDF leaders fell from the public top 10, while general detectors climbed from public ranks above 1,000 into the top 20](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-7.webp)

Shared work moved the field: Radek's essays, Darek's DAIGT datasets, James Day's continuations, Ertugrul Demir's tokenizer thread, Ahmet Erdem's unsupervised baseline (adopted by 1st). Alejandro Mosquera asked early whether TF-IDF's "unreasonable" strength was an artefact of this test set. The shake-up said yes: LLMLab fell from 1 to 9, Secret Sauce 2 to 21, CPMP 4 to 163 and J.M 5 to 105, while 6th, 7th and 8th climbed from public 2,995, 2,357 and 1,031. CPMP's post-mortem, ["The curse of early success"](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470154): 0.970 public from a test-fit vocabulary meant the score never asked him to build general data or models.

![Training-data scale against private AUC: beyond about 100k rows more rows did not buy rank, and first place had the most diverse mix rather than the largest](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-8.webp)

Scale mattered up to a point (8th's 44k-to-800k jump), then stopped: 5th trained on 1.7M rows, 1st on 160k. Past roughly 100k rows, what you generated beat how much.

## 11. What did not work

The failures repeat across teams, which makes them more reliable than any single success.

![Abandoned ideas fell from the score they were tuned on, while general detectors rose: arrows from local or public AUC to private AUC](/imgs/blogs/kaggle-detect-ai-generated-text-solutions-34.webp)

| Idea | Who and what happened | Why it failed here |
|---|---|---|
| Hard-example mining with leaderboard stopping | 3rd: 0.927 public, 0.845 private | Every round selected for the public split |
| Fine-tuned 7B classifier on small data | 12th: 0.642 public. 13th: about 1.00 local, 0.69 private | A flexible model memorises the quirks of few generators; 1st used the same model class on 160k diverse rows and got 0.984 |
| Fine-tuned RoBERTa detector | 8th: 0.98 CV, 0.674 private. 14th: overfitted | The pretrained detector's generality is the asset, and tuning removes it |
| Correcting typos | 8th and 12th: worse. 9th: +0.006 public, -0.001 private | Repair adds its own errors and erases a feature the model could train through |
| MLM pretraining on test text | 7th: 0.689. 13th: no gain | 9,000 essays are too few to help a pretrained model; 1st used it only for a tiny model with random weights |
| Instruct model tuned to mimic PERSUADE | 12th and 13th: quality or score dropped | 2nd and 7th got the student style from fine-tuned LLMs or a base model with a document to continue |
| Longer training inputs | 7th: 0.965 at 512, 0.957 at 1,024. 13th: nothing above 512 helped | Unclear: 5th trained at 1,024 without harm, so the cause may be configuration |
| Reward model, pairwise ranking, token-level NER | 19th: none beat the simple blend | A new objective does not fix unmatched training data |

CPMP's deobfuscation is the exception in the fourth row. His fast repair, which reverses one letter substitution per essay, gained 0.005 on both boards ([470151](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470151)). It only touched *systematic* corruption and only when more words became valid, which is David Austin's rule from section 7 in practice.

## 12. Lessons that transfer

1. **Build the training set; the model is secondary.** Coverage beats volume ([synthetic data generation](/blog/machine-learning/training-data/synthetic-data-generation)); deduplicate against your eval data ([deduplication at scale](/blog/machine-learning/training-data/deduplication-at-scale)).
2. **Pretrain broad, then adapt narrow.** 2nd adapted with student-mimicking generators, 5th by distilling on the test set ([knowledge distillation fundamentals](/blog/machine-learning/edge-ai/knowledge-distillation-fundamentals)).
3. **Train through random noise, repair systematic noise.** Put typos on generated training text so noise stops carrying the label (1st, 4th, 5th).
4. **Keep one low-capacity model on frozen language-model statistics**, ideally fitted on human text only, as a robustness anchor (6th, 8th).
5. **For AUC, ensemble ranks**, and decide final weights by a written argument when CV is meaningless (1st, 4th).
6. **Select a submission you would defend on unseen prompts**, not your public best (2nd, 13th). A 7B classifier ([LoRA and QLoRA](/blog/machine-learning/reinforcement-learning/lora-qlora-for-rlhf)) comes only after the data is right.

Other levers, same lens: [LLM Science Exam](/blog/machine-learning/learn-from-kaggle/kaggle-llm-science-exam-solutions) (retrieval), [LLM Prompt Recovery](/blog/machine-learning/learn-from-kaggle/kaggle-llm-prompt-recovery-solutions) (metric insight), [LMSYS Chatbot Arena](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions) and the [WSDM Cup multilingual arena](/blog/machine-learning/learn-from-kaggle/kaggle-wsdm-cup-multilingual-arena-solutions) (model fit). For the lever itself, see [synthetic data as the edge](/blog/machine-learning/learn-from-kaggle/kaggle-llm-synthetic-data-as-the-edge) and [metric exploits and shake-ups](/blog/machine-learning/learn-from-kaggle/kaggle-llm-metric-exploits-and-shake-ups).

## References

Ranks and scores come from the Kaggle leaderboard API, pulled 2026-10-28; writeups re-checked 2026-12-05 and code, slides and datasets read on 2026-12-25.

**Competition**

- [Overview](https://www.kaggle.com/competitions/llm-detect-ai-generated-text)
- [Writeups tab](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/writeups)
- [PERSUADE match](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/452172)
- [Radek's 500 essays](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/452155)
- [0.963 with BERT, James Day](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/465882)
- [Custom tokenizers, Ertugrul Demir](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/458522)
- [The curse of early success, CPMP](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470154)
- [Ultra fast deobfuscation, CPMP](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470151)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Udbhav Bamba, Raja Biswas, Nicholas Broad | [long](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/473295) · [short](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470121) | [repo](https://github.com/rbiswasfc/llm-detect-ai) · [notebook](https://www.kaggle.com/code/nbroad/r100-ensemble) | [ai-mix-v26 data](https://www.kaggle.com/datasets/conjuring92/ai-mix-v26) |
| 2nd | Guanshuo Xu | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470395) | [notebook](https://www.kaggle.com/code/wowfattie/daigt-2nd-place) | [data, code, slides](https://www.kaggle.com/datasets/wowfattie/daigtpretraindata) |
| 3rd | nlp team | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470333) | [repo and model summary](https://github.com/yevmaslov/LLM-DAIGT-3rd-place-solution) · [notebook](https://www.kaggle.com/code/evgeniimaslov2/llm-daig-3rd-place-solution) | in the repo |
| 4th | Ertugrul & Chase | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470179) · [Chase](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471934) | [notebook](https://www.kaggle.com/code/chasembowers/4th-place-solution) | [Notion article](https://chase-bowers.notion.site/chase-bowers/Softmax-Sleuthing-Refinement-via-Pseudo-Labels-073105e20953455c888d489dd8e72514) |
| 5th | Linguistic Ninjas | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470093) | [repo](https://github.com/jday96314/AiContentDetection) · [notebook](https://www.kaggle.com/jsday96/multi-context-students/) | [dataset](https://www.kaggle.com/datasets/jsday96/ai-content-detection) |
| 6th | Davide Cozzolino | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471831) | [repo](https://github.com/davin11/entropy-based-text-detector) | [report](https://github.com/davin11/entropy-based-text-detector/blob/main/Documentation.pdf) |
| 7th | Hao Mei | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470643) | [repo](https://github.com/Tailen/Kaggle-Detect-AI-Generated-Text-7th-Solution) | [CMU poster](https://kilthub.cmu.edu/articles/poster/Detecting_AI-Generated_Essays_with_Synthetic_Data_Generation_and_Two-Stage_Fine-tuning/26128867/1) |
| 8th | Abdullah Meda | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470224) | [notebook](https://www.kaggle.com/code/abdullahmeda/8th-lb-solution-ppl-gltr-features) | [demo](https://huggingface.co/spaces/abdullahmeda/detect-ai-text) |
| 9th | LLMLab | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470255) | not public | none |
| 10th | IC2 | no writeup | none | none |
| 11th | Data Driven Poets | no thread | [repo](https://github.com/teitlax/kaggle_llm-detect-ai-generated-text) | [slides](https://teitlax.github.io/kaggle_llm/) |
| 12th | Uesugi Erii | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470396) | not public | none |
| 13th | RB | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470593) | [notebook](https://www.kaggle.com/code/rashmibanthia/llm-detect-13th-gold-solution) | none |
| 14th | takaito | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470193) | not public | none |
| 15th to 17th, 20th | FakeDetectLab, 冲冲冲！, Magus, Shimataro | no writeup | none | none |
| 18th | ai galvatron | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470061) | not public | none |
| 19th | Darek Kłeczek | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470181) | not public | none |

**Writeups below the top 20**

| Rank | Team | Writeup |
| --- | --- | --- |
| 21st | Secret Sauce | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470148) |
| 23rd | SprAut23333 | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470153) |
| 24th | KimSeungHee and danielchae | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470077) |
| 25th | Junrui Wang | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470134) |
| 29th | ACEs | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470256) |
| 34th | ML@Berkeley NMEP | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470353) |
| 40th | Kelvin (1st efficiency prize) | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471898) |
| 42nd | Jie Wu | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470290) |
| 47th | SuperFei (4th efficiency) | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471788) |
| 55th | Kirderf | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470208) |
| 74th | Vignesh | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470237) |
| 98th | crayola | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470178) |
| 113th by title (107th on the API) | rei endo | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470460) |
| 121st | Zhecheng Li | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471050) |
| 130th | detect or correct | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470086) |
| 191st | Murat Cihan Sorkun | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470306) |
| 283rd | compleX | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470449) |
| 316th | Beat TFIDF (3rd efficiency) | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471216) · [team overview](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471309) |
| 364th | batprem | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470122) |
| 373rd | Yuekai Xu | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470075) |
| 327th | Neko (5th efficiency) | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471980) |
| 1597th | yellowleaf (7th efficiency) | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/479428) |
| 1620th | Rushali Grandhe | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470197) |
| 1940th | rho-guy | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470219) |
| 2254th | stefanoclss | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470198) |
| 2797th | Dylan Liu | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470135) |
| 2nd efficiency | Zaakcii Ru | [discussion](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471201) |

**Code and earlier work**

- [1st, randomised generation](https://github.com/rbiswasfc/llm-detect-ai/blob/1e82418d012fcc8a1c982da01c338a37ab409b2e/code/generate_r_clm.py#L136-L158)
- [1st, ranking loss](https://github.com/rbiswasfc/llm-detect-ai/blob/1e82418d012fcc8a1c982da01c338a37ab409b2e/code/r_ranking/ai_model.py#L8-L20)
- [1st, Ghostbuster features](https://github.com/rbiswasfc/llm-detect-ai/blob/1e82418d012fcc8a1c982da01c338a37ab409b2e/code/ghostbuster/symbolic.py#L344-L371)
- [6th, entropy and surprisal](https://github.com/davin11/entropy-based-text-detector/blob/c2f3d555283376ff3574ca3ac28fcbc8dec389f1/train.py#L11-L28)
- [7th, SlimPajama generation](https://github.com/Tailen/Kaggle-Detect-AI-Generated-Text-7th-Solution/blob/642e8f762c6c3e32c22fdc0180452a6a55ec43bc/datasets/slimpajama/generate_offline.py#L11-L30)
- [8th, GLTR rank buckets](https://huggingface.co/spaces/abdullahmeda/detect-ai-text/blob/d182f2852e6de8824fb6b3c1daa3cd651ebd11d3/app.py#L54-L72)

**Papers**

- [Ghostbuster (Verma et al., 2023)](https://huggingface.co/papers/2305.15047)
- [Fast-DetectGPT (Bao et al., 2023)](https://arxiv.org/abs/2310.05130)
- [GLTR (Gehrmann et al., 2019)](https://arxiv.org/pdf/1906.04043.pdf)

**Related posts on this blog**

- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [BPE tokenizer](/blog/machine-learning/large-language-model/bpe-tokenizer)
- [Synthetic data generation](/blog/machine-learning/training-data/synthetic-data-generation)
- [Deduplication at scale](/blog/machine-learning/training-data/deduplication-at-scale)
- [Knowledge distillation fundamentals](/blog/machine-learning/edge-ai/knowledge-distillation-fundamentals)
- [LoRA and QLoRA](/blog/machine-learning/reinforcement-learning/lora-qlora-for-rlhf)
- [LLM Science Exam](/blog/machine-learning/learn-from-kaggle/kaggle-llm-science-exam-solutions)
- [LLM Prompt Recovery](/blog/machine-learning/learn-from-kaggle/kaggle-llm-prompt-recovery-solutions)
- [LMSYS Chatbot Arena](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions)
- [WSDM Cup multilingual arena](/blog/machine-learning/learn-from-kaggle/kaggle-wsdm-cup-multilingual-arena-solutions)
- [Synthetic data as the edge](/blog/machine-learning/learn-from-kaggle/kaggle-llm-synthetic-data-as-the-edge)
- [Metric exploits and shake-ups](/blog/machine-learning/learn-from-kaggle/kaggle-llm-metric-exploits-and-shake-ups)
