---
title: "Kaggle Eedi Mining Misconceptions: how the top 20 teams ranked 2,500+ ways to be wrong"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "A synthesis of the top-20 writeups from Kaggle's 2024 Eedi competition: why every serious team built a Qwen2.5 retrieve-then-rerank stack, how the winner fed a 72B listwise reranker on two T4s, and why synthetic questions for never-seen misconceptions decided the leaderboard."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "retrieval", "reranking", "synthetic-data", "qwen", "lora", "quantization", "education"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 112
---

> **TL;DR.** Kaggle's Eedi competition (September to December 2024, 1,446 teams, a USD 55,000 prize pool) gave you a math multiple-choice question and one wrong answer, and asked you to rank a pool of about 2,587 named misconceptions so that the one which explains the wrong answer lands near the top. The metric was MAP@25. Raja Biswas, solo as team MTH 101, won with 0.63881 private, 0.034 clear of second, using a cascade of LLMs (an e5-mistral-7B plus Qwen2.5-14B retriever ensemble, then Qwen2.5 14B, 32B and 72B rerankers on shrinking lists) trained on 10.6k synthetic questions that Claude 3.5 Sonnet wrote for groups of easily confused misconceptions. Every one of the 15 top-20 teams that published a writeup ran a LoRA-tuned retrieve-then-rerank stack; 13 of them generated synthetic questions. **The lesson:** when most test labels never appear in training, the edge is manufacturing training rows for those labels and checking your validation actually contains them.

![Lever strip with Data lit for Eedi](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-1.webp)

The strip above is the series frame: five levers, one lit per competition. Eedi is a data competition wearing a retrieval costume. Almost every team built the standard search funnel; what separated the podium from 15th was how each team created examples of misconceptions nobody had labelled, and how honestly it measured that. The [Science Exam post](/blog/machine-learning/learn-from-kaggle/kaggle-llm-science-exam-solutions) covers the retrieval half; this one is about what changes when you retrieve a label instead of a paragraph.

## The task in 60 seconds

Eedi runs Diagnostic Questions: four-option math questions where each of the three distractors was written to catch one specific misconception, so a wrong answer tells a teacher *why* the student is wrong. Experts tagged misconceptions by hand. The competition, hosted with Vanderbilt University and The Learning Agency Lab, asked for a model that does the tagging.

![Budget card: two 16 GB T4s, nine hours, internet off](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-20.webp)

Submissions were offline Kaggle notebooks, nine hours, any public weights allowed. The GPU was Kaggle's pair of 16 GB T4s, the constraint that shaped every top pipeline: a 72B model fits only 4-bit quantised and split across both cards. Training data was about 1.8k questions; the data page puts the hidden test at about 1,000, forum probing at about 685. The public board scored only 28% of it. Leaderboard prizes were USD 12k, 8k, 5k and 5k, plus a CPU-only efficiency track at 12k, 8k and 5k.

![Illustrative question with each wrong answer mapped to a misconception](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-3.webp)

The question above is illustrative, in the dataset's style. For ${3 + 2 \times 4}$, a student answering 20 worked left to right, 9 added everything, 24 multiplied everything. Each row is one (question, wrong answer) pair with construct and subject text; the target is one ID from `misconception_mapping.csv`. Text came from images via human-in-the-loop OCR, so LaTeX fragments were part of the input.

The decisive fact surfaced early in the forum: most misconceptions appear only once in train. Third place counted more than 900 of the roughly 2,587 that never appear at all, and the task asked for generalisation to unseen ones. That turned a ranking problem into a zero-shot labelling problem.

## The metric: MAP@25, worked on four rows

Each row has exactly one correct misconception, so mean average precision collapses to something simple. You submit 25 misconception IDs per row in order.

$$
\text{MAP@25} = \frac{1}{U}\sum_{u=1}^{U} \frac{\mathbb{1}[r_u \le 25]}{r_u}
$$

Here $U$ is the number of (question, wrong answer) rows and $r_u$ is the rank at which the correct misconception appears in row $u$'s list. A hit at rank 1 is worth 1, rank 2 is worth one half, rank 5 a fifth, and a miss outside the 25 is worth nothing.

![MAP@25 on four toy rows, mean 0.425](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-4.webp)

Four rows with the truth at ranks 1, 2, 5 and absent score $(1 + 0.5 + 0.2 + 0)/4 = 0.425$. The shape of ${1/r}$ means almost all value sits in the top three slots, and slots 9 to 25 together are worth at most ${1/9}$ per row. That is why the winner filled them from a cheap model and spent the expensive one on the top five.

## What made it hard

Three things, stacked.

**Counterfactual reasoning.** The winner put it plainly: LLMs are good at solving math and bad at pretending to be a novice who makes a specific error, or at being a tutor who names that error. Solving ${3 + 2 \times 4}$ is easy; explaining which flawed rule yields 24 is a different skill, and it is the one the metric rewards.

**Near-duplicate labels.** The pool contains near-duplicate misconceptions. A contrastive retriever treats every other label in the batch as a negative, so two phrasings of one idea punish each other; 1st and 14th place both changed batch construction to avoid it.

**Unseen labels and a small public split.** A model trained only on train ranks the labels it has seen above the ones it has not. And any choice tuned on the public board was tuned on 28% of the test.

## The top-20 scorecard

All 20 teams from the private leaderboard. "Public" is the public rank and the move to private (positive means the team rose). Five teams, ranks 16 to 20, published no writeup; their methods are unknown and stay unknown here.

| Rank | Team | Private | Public (move) | Key idea | Source |
|---|---|---|---|---|---|
| 1 | MTH 101 (Raja Biswas) | 0.63881 | 6 (+5) | e5-mistral-7B + Qwen2.5-14B retrievers, 14B then 32B pointwise, 72B listwise top 5; Claude synthetic questions in confusable clusters; 72B-teacher distillation; distilled CoT | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/mth-101-1st-place-detailed-solution) |
| 2 | CQYR | 0.60480 | 8 (+6) | Linq-Mistral + 2x Qwen2.5-14B retrievers; sliding-window listwise rerank with 14B, then a 72B + Llama-3.3-70B + 14B blend on ranks 1 to 10 | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/cqyr-2nd-place-solution) |
| 3 | Waseda Pochi | 0.60248 | 1 (-2) | anhvth226 public Qwen-14B embedder + 14B fold embedders, Qwen-32B-AWQ with 6 LoRAs, LB-probed boost for unseen misconceptions | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/waseda-pochi-3rd-place-solution-with-magic-boost) |
| 4 | takoi & charmq & kami | 0.60044 | 3 (-1) | Unseen-only candidate slots, 100-shot synthetic prompts, three 32B pointwise rerankers, seen labels x0.40 | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/takoi-charmq-kami-4th-place-solution) |
| 5 | Ebi & ktr | 0.59765 | 4 (-1) | Weak 1.5B retriever, Qwen2.5-32B listwise over 52 single-letter options x 2 windows; SubjectId folds | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/ebi-ktr-5th-place-solution) |
| 6 | Nikita Babich | 0.58998 | 5 (-1) | Four retrievers, 32B 50-option reranker with self-distillation and rephrased-label TTA | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/nikita-babich-6th-place-solution) |
| 7 | terekaerumasahmet | 0.58693 | 2 (-5) | Rank-vote of three 32B reranker pipelines (two with their own retrievers); iterative unseen boost | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/terekaerumasahmet-private-7th-public-2nd-place-sol) |
| 8 | Yannan Chen | 0.58160 | 13 (+5) | Four 14B fold retrievers, one 32B yes-logit reranker, wise-FT merge at alpha 0.8 | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/yannan-chen-8th-place-solution) |
| 9 | Study Hard | 0.57114 | 7 (-2) | GPT-4o synthetic filtered by the retriever; 50-token rationales; 32B causal-LM reranker | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/study-hard-private-9th-public-7th-place-solution) |
| 10 | sayoulala | 0.56616 | 19 (+9) | Author of the recipe thread; 14B + Coder-14B retrievers, 32B 25-option reranker, fold-LoRA fusion | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/sayoulala-10st-place-solution-summary) |
| 11 | H&Y&L | 0.56496 | 9 (-2) | Three-stage curriculum on real external data instead of synthetic; 32B retriever and reranker | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/h-y-l-private-11th-public-9th-place-solution-summa) |
| 12 | chizhu | 0.56429 | 18 (+6) | Concatenated embeddings of three 14B retrievers; rerankers on random 25-of-50 subsets | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/chizhu-12th-place-solution) |
| 13 | qwenqwenqwen... | 0.56133 | 26 (+13) | Math-7B solution as retriever input; 32B listwise over 100, then 72B listwise over 25 in fp16 layer by layer | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/qwenqwenqwenqwenqwenqwenqwenqw-13th-place-solution) |
| 14 | eeee (rsi) | 0.55874 | 16 (+2) | False-negative masking; 32B pointwise reranker that sees the whole list and reuses the KV cache | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/eeee-rsi-14th-place-solution) |
| 15 | iws | 0.55392 | 10 (-5) | Progressive mining SFR to 14B to 32B; random rather than hardest negatives | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/iws-15th-place-solution) |
| 16 | mathminds | 0.55306 | 17 (+1) | unknown | no writeup |
| 17 | B.Z.Z.Z.L. | 0.55085 | 11 (-6) | unknown | no writeup |
| 18 | Ilya Novoselskiy | 0.54993 | 23 (+5) | unknown | no writeup |
| 19 | LRKBY | 0.54805 | 12 (-7) | unknown | no writeup |
| 20 | JIN | 0.54603 | 29 (+9) | unknown | no writeup |

Read the private column as a cliff then a slope. MTH 101 is 0.034 ahead of 2nd; ranks 2 to 5 sit inside 0.008 of each other; the remaining fifteen descend gently to 0.546.

## The top-20 landscape

![Top-20 technique matrix](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-5.webp)

The matrix counts only what the 15 top-20 writeups report; an empty cell means "not reported". I recomputed the counts from the cells.

**Table stakes.** All 15 used LoRA. 14 of 15 used a decoder LLM, nearly always Qwen2.5-14B, as the retriever (5th used a 1.5B Stella model). 13 of 15 had a Qwen2.5-32B in the final rerank, 13 of 15 ran 4-bit inference, and 13 of 15 generated synthetic questions, 10 with a frontier API model (Claude 3.5 Sonnet, GPT-4o or Gemini 1.5 Pro). Most started from sayoulala's public recipe for an LLM recall model (CV 0.490, LB 0.352). The [contrastive losses for retrieval post](/blog/machine-learning/recommendation-systems/sampled-softmax-and-contrastive-losses-for-retrieval) covers the loss.

**What separated 1 to 5 from 6 to 20.** Two things, both visible in the matrix.

- **Bigger final rerankers.** Only 1st, 2nd and 13th ran a 70B-class model; 4th ran three 32B rerankers and 5th reranked a deep top 104. Below 5th, one 32B was the norm.
- **Explicit work on unseen labels.** ConstructId folds (1st), SubjectId folds (5th), offline misconception explanations (2nd), an LB-probed boost (3rd), unseen-only slots and seen-label down-weighting (4th). Below 5th, most teams used QuestionId folds and no unseen handling (exceptions: 6th, 7th, 14th).

**Contradictory findings.** The writeups disagree; test on your own data before picking a side.

| Question | Said yes | Said no |
|---|---|---|
| Hard-negative mining helps the retriever? | 8th ("very helpful"), 14th (per-epoch refresh) | 1st (iterative mining did not work), 5th (relaxed negatives), 15th (random from top 200 on purpose) |
| Synthetic rows help the reranker? | 1st, 4th (+~0.01 private) | 6th ("did not work"), 3rd ("added little") |
| 72B reranker beats 32B? | 1st, 2nd | 6th ("the same results as for 32B") |
| QwQ-32B-Preview useful? | 2nd (as a retriever, 0.500 private) | 1st, 5th, 7th (as a reranker) |
| Reasoning text in the reranker? | 1st (+0.019) | 13th (step-by-step solutions hurt), 12th (its weakest member) |

My reading of the pattern: what helped depended on what the team's retriever already did well.

## The winning solution: MTH 101

Raja Biswas made two decisions most teams did not: spend the large-model budget on the top five candidates only, and generate synthetic data for *groups* of confusable labels. He published more than any other team: a [detailed writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/mth-101-1st-place-detailed-solution), an [end-of-competition summary](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551402), the [training code](https://github.com/rbiswasfc/eedi-mining-misconceptions) under an MIT licence, the [selected inference notebook](https://www.kaggle.com/code/conjuring92/eedi-a2-pipeline), the [clustering notebook](https://gist.github.com/rbiswasfc/8d2bfec5c2a358e8beeb2df390111f9d), the [synthetic dataset](https://www.kaggle.com/datasets/conjuring92/eedi-mcq-dataset) and the [reasoning dataset](https://www.kaggle.com/datasets/conjuring92/eedi-cot-sonnet-6k). Where the writeup and the code disagree, I say which I follow. For the general funnel shape, see [retrieval, ranking and reranking](/blog/machine-learning/recommendation-systems/the-recommendation-funnel-retrieval-ranking-reranking).

He started from a written list of hypotheses: synthetic data should help generalisation to unseen labels, math makes synthetic data checkable, distillation from large teachers should be strong, distilled chains of thought should help on hard rows, quantisation calibration could matter, and full fine-tuning might beat LoRA. The four about data and distillation held up. Quantisation calibration he measured once, on a single 32B reranker (the table in Stage 4), and it mattered only a little. Recovery adapters and full fine-tuning he never tried. He credits the list with keeping him on ideas whose first attempts failed, which is what happened to synthetic data.

![The 1st place funnel with candidate counts, recall and private MAP after each stage](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-21.webp)

The funnel above carries the real numbers from the writeup and the notebook: the list shrinks from 2,587 labels to five, which the last stage only reorders, the truth stays in the list most of the time, and private MAP@25 climbs from 0.475 to 0.638.

### The pipeline at a glance

| Stage | Model(s) in the selected notebook | Candidates in, out | Public | Private |
|---|---|---|---|---|
| Retrieve | e5-mistral-7b-instruct + Qwen2.5-14B embedders, similarities averaged | 2,587 in, 32 to 64 out (mean 38.2) | 0.524 | 0.475 |
| Rerank 1 | Qwen2.5-14B pointwise | 32 to 64 in, 8 out | 0.611 | 0.615 |
| Rerank 2 | Qwen2.5-32B pointwise | 8 in, 5 out | 0.636 | 0.625 |
| Rerank 3 | Qwen2.5-72B listwise | 5 in, 5 ordered | 0.643 | 0.638 |

Source: the per-stage scores printed under the pipeline diagram in the [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/mth-101-1st-place-detailed-solution); model names and counts from the [notebook](https://www.kaggle.com/code/conjuring92/eedi-a2-pipeline). The first row is his best encoder-only submission, an ensemble that is not quite the one he shipped (next subsection).

The 14B reranker is worth +0.140 private on its own; the 32B and 72B together add +0.023. The cascade is mostly a very good 14B with two polishing passes on the head of the list, and the polishing is what turned a score that alone would still have finished 2nd (0.615 against 2nd place's 0.605) into a 0.034 win.

### Stage 1: a retriever tuned for recall, not MAP

**What.** Decoder LLMs used as embedders, trained with [multiple-negatives ranking loss](https://sbert.net/docs/package_reference/sentence_transformer/losses.html#multiplenegativesrankingloss): each (question, wrong answer) query is pulled toward its misconception and pushed from the other 127 misconceptions in a batch of 128. The writeup gives LoRA rank 64, alpha 128 on all linear layers, LoRA+ style learning rates (1e-5 for the A matrices, 5e-5 for B), batch 128, temperature 0.01 and 12 epochs. The repo configs differ on epochs (4 for the Qwen 14B pretraining run, 5 for its fine-tune, 8 for e5-mistral, 10 for bge-en-icl), so treat "12" as the writeup's number rather than a fact about every model. He tracked MAP@25 and recall@32 and optimised **recall@32**: the retriever only has to get the truth into the list.

He trained four retrievers. The writeup reports them in a table, reproduced here:

| Model | Backbone | Val MAP@25 | Val recall@32 | Public | Private |
|---|---|---|---|---|---|
| 1 | e5-mistral-7b-instruct | 0.476 | 0.921 | 0.466 | 0.417 |
| 2 | bge-en-icl | 0.493 | 0.909 | 0.463 | 0.419 |
| 3 | Qwen2.5-14B | 0.486 | **0.937** | 0.449 | 0.451 |
| 4 | Qwen2.5-14B + reranker distillation | **0.528** | 0.926 | **0.493** | **0.456** |

![Four retrievers on recall@32 against MAP@25, with the two he shipped marked](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-23.webp)

Model 4 has the best MAP and the best leaderboard scores, yet he shipped Models 1 and 3: hard negatives and distillation from the reranker sharpened the top of the list (MAP up 0.042) while losing recall (down 0.011), and a reranker downstream can fix the order but never a missing truth. His summary says the two metrics were "often inversely correlated" for his retrievers. His best encoder-only submission (Models 1, 2 and 4) scored 0.524 public, 0.475 private; the 14B alone, Model 3, scored 0.449 and 0.451. The selected notebook averages Model 1 and Model 3, both loaded in 4-bit.

**Three tricks that moved recall**, all from the writeup:

1. **Temperature 0.01** instead of the usual 0.02 for LLM embedders, which sharpens the softmax over 128 candidates.
2. **One example per misconception per batch.** With in-batch negatives the 128 × 128 similarity matrix has positives on the diagonal; because many questions share one misconception, random batching would put a true match off the diagonal and train the model to push it away. He built batches so that cannot happen.
3. **Pretrain on everything first.** The Qwen 14B was trained on all synthetic data *before* curation, the LoRA merged, and then fine-tuned on the curated mix.

**Dynamic cutoff.** He kept the top 32 plus up to 32 more whose similarity is within a margin of the top score. The summary says the margin was 0.06; the selected notebook uses 0.05 with the comment `# ave n -> 38.2, recall -> 96.5`. So a typical row sends 38 candidates on, ambiguous rows up to 64, and the truth is in the list 96.5% of the time on his validation fold.

**What failed:** iterative hard-negative mining (including negatives mined by fine-tuned retrievers and de-noised with reranker scores, which "was ineffective to improve long tail recall"), bigger effective batches through cross-device negatives, batches grouped by SubjectId, and converting the decoder to a bidirectional encoder in the NV-Embed-v2 style.

**Why it worked here.** Recall@32 is the ceiling on everything after it, and the head of the funnel is cheap. A 3.5% miss rate caps the pipeline's MAP at about 0.965; a retriever tuned for MAP at the cost of a point of recall trades a gain the rerankers would have delivered anyway for a loss they cannot recover.

**Assessment.** The recall-over-MAP choice is the most transferable decision in the whole solution and cost nothing. The batch construction is the second most transferable: any many-to-one retrieval task (tickets to known issues, claims to policy clauses) has the same false-negative trap. The retriever itself was not special; 2nd place's Linq-Mistral plus two 14B retrievers covered the same ground, and 5th place showed a weak 1.5B retriever can be rescued by a deep rerank.

### Stage 2: synthetic questions for clusters of confusable misconceptions

This is the lit lever. His first attempt, one misconception per prompt with no reference questions and no curation, produced data that failed on all four properties he wanted: the keyed answer correct (accuracy), each wrong answer caused by the stated misconception (diagnostic power), that misconception being the *most* precise one in the pool (resolution), and coverage of topics (diversity). Generating one question per label teaches each label in isolation; the ranker needs the *boundary* between labels that look alike.

**Clustering.** The [clustering notebook](https://gist.github.com/rbiswasfc/8d2bfec5c2a358e8beeb2df390111f9d) takes the top 8 misconceptions of each validation row from the reranker's out-of-fold predictions and counts how often each pair appears together. Two labels that keep showing up in the same top 8 are labels the model confuses. The gist has no licence, so here is a paraphrase rather than the code:

```python
# Paraphrase of 16_group_generation.ipynb (the gist has no licence).
cooc = defaultdict(Counter)
for top8 in ranker_oof_top8:              # one list per validation row
    for a, b in combinations(top8, 2):
        cooc[a][b] += 1; cooc[b][a] += 1  # symmetric pair counts

# Seed one cluster per misconception, most-confused first, then add its
# strongest co-occurring partners until the cluster has 16 to 24 labels,
# at least 3 seen in train and at least 3 never seen.
```

The outputs printed in the gist: **2,438 clusters**, 16 to 19 labels each (mean 16.14), clusters overlap so one label sits in many of them, 37.5% of all slots are never-seen labels, and 98.42% of the 2,587 misconceptions appear somewhere. The never-seen quota is the detail I would copy: it forces generation toward the labels that dominate the test.

![One real cluster from the winner's prompt, the reference question, and how a generated question is judged and deduplicated](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-22.webp)

The figure uses the real perimeter cluster the author posted in the comments, sixteen labels that differ by a word ("only adds two sides", "only adds the marked lengths", "multiplies instead of adds"), with one reference question in the same style: a rectangle with perimeter 5.6 cm and base 1.02 cm, correct answer 1.78 cm.

**Generation.** Claude 3.5 Sonnet received the cluster's misconceptions, reference questions from the same cluster (4 to 5 per the writeup; the repo config uses 5), and a request for 5 new questions. The prompt, drafted with [Anthropic's metaprompt tool](https://github.com/anthropics/anthropic-cookbook/blob/main/misc/metaprompt.ipynb), asks for three phases: an `<analysis>` of how each reference question maps wrong answers to misconceptions, a `<planning>` pass listing the misconceptions not yet covered, then the questions. Three of its guidelines do most of the work:

- "Make sure each incorrect answer maps clearly to exactly one misconception."
- "Pay careful attention to subtle differences between the misconceptions and observe which one is the most appropriate for a given incorrect answer."
- "Questions should be of higher difficulty level than reference MCQs."

The output schema has a misconception name per option A to D, so each wrong answer arrives already paired with its label. Raw volume is 5 × 2,438, about 12.2k questions before curation (my arithmetic; the writeup does not state it).

**Curation.** GPT-4o, as judge, solves the problem, traces how the stated misconception would lead to the wrong answer, and scores the link 0 to 10 (10 "direct result of misconception", 0 "no alignment"). He picked GPT-4o over Claude by "vibe test": it felt more sensitive to the scale. In the repo's judge script an example only counts as good at a score above 9, that is a 10; the writeup does not state the cut used for the released set.

**New labels.** Claude also invented misconceptions outside the pool, more than 4,000 of them before deduplication. Merging them naively would add paraphrases of existing labels as false negatives. His rule: normalise strings and match; then embed with gte-base and treat similarity at least 0.995 as the same label; drop anything between 0.95 and 0.995 as an ambiguous near-paraphrase; keep the rest as new labels. The released pool has 4,791 misconceptions, so about 2,200 new labels survived (4,791 minus 2,587).

The result: 1.8k competition questions plus 10.6k synthetic ones over 4,791 misconceptions, [published on Kaggle](https://www.kaggle.com/datasets/conjuring92/eedi-mcq-dataset). He recommends answer.ai's [post on synthesising data](https://www.answer.ai/posts/2024-10-15-how-to-synthesize-data.html) as the inspiration; the [synthetic data generation post](/blog/machine-learning/training-data/synthetic-data-generation) here covers the generic generate, judge, dedup loop.

**Why it worked here.** The test is mostly labels nobody trained on, and the metric rewards getting the single right label to slot 1 among near-paraphrases. Clustered generation attacks both: it writes rows for unseen labels (the quota) and it writes them *against* their confusable neighbours, so every synthetic question is a hard negative set with a known answer.

**Assessment.** The synthetic data alone did not carry the gain; how it entered training did (next stages). He never trained the 14B on synthetic data with plain labels, because he expected the labels to stay noisy after curation, so the ablation cannot separate "more data" from "teacher-labelled data". Fourth place reached a similar idea from the other side (100-shot prompts and unseen-only candidate slots), and 6th place reported synthetic data "did not work" for its reranker; the difference I see is that only 1st place generated for clusters and then let a teacher, not the generator, decide the soft labels.

### Stage 3: distilled "reasoners"

**What.** Claude 3.5 Sonnet was shown the question, the correct and the wrong answer, the true misconception and several related ones, and asked to reconstruct the student's faulty reasoning in 5 to 6 sentences. The prompt order mattered: correct calculation first, then the wrong calculation, then the flaw, then how it differs from the related misconceptions, with an explicit "do not restate the problem or name the misconception". He found Claude otherwise named the misconception up front, which would leak the label. The texts were not curated.

Three students learned to write the same reasoning **without** seeing any misconception: Qwen2.5-Math-7B (trained on a set named `eedi-cot-sonnet-6k`), Qwen2.5-14B and Qwen2.5-32B (`eedi-cot-sonnet-4k`), LoRA rank 64, alpha 128, 2 epochs, with `lm_head` trained here. At inference vLLM sampled at temperature 0.7, top-p 0.8, 256 tokens. A notebook comment times 256 inputs at about 2 minutes for the 7B and 12 for the 32B.

**Why it worked here.** The rerankers have to do counterfactual reasoning ("what would a student who believes X answer?"), which the writeup calls the thing LLMs are "not so great at" (its reference list includes the [Novice Learner and Expert Tutor paper](https://arxiv.org/abs/2310.02439) on exactly this gap). A narrated mistake turns that into matching: the misconception name that best paraphrases the narration wins. Adding the 14B reasoner's text to 50% of 14B-reranker training rows was worth +0.019 private.

**Assessment.** Cheap and transferable: a few thousand teacher rationales, three small LoRAs, a few minutes of inference. One loose end: in the selected notebook the 14B reranker runs with `use_cot: false` while the 32B uses the 14B reasoner's text and the 72B gets all three, so the +0.019 measured on the 14B reached the final submission through the later stages. Thirteenth place found step-by-step *solutions* hurt; the difference is that these texts explain the wrong answer, not the right one.

### Stage 4: three rerankers on shrinking lists

**Pointwise 14B and 32B.** Each scores one (row, misconception) pair. The prompt ends in a yes/no question and the score is logit("Yes") minus logit("No") at the last position. A training group holds 1 positive and its negatives for one row, and cross-entropy over the group picks the positive. He trained most models with a classifier head first and switched to Yes/No tokens late, with similar scores, to use vLLM's built-in prefix caching; he calls prefix caching "key" for the 14B, which reads the same long prompt prefix for 38 candidates per row. `lm_head` stays frozen because unfreezing a 150k-token head costs memory to train two tokens.

The training loss is where the teachers come in. This excerpt is copied from [`ranker_model.py`](https://github.com/rbiswasfc/eedi-mining-misconceptions/blob/main/code/ranker_pointwise/ranker_model.py), lines 123 to 143 (MIT licence):

```python
    def forward(self, input_ids, attention_mask, labels=None, teacher_logits=None, ce_mask=None, teacher_mask=None, temperature=1.0, **kwargs):
        logits, yes_logit_mean, no_logit_mean = self.encode(input_ids, attention_mask)

        loss = None
        distillation_loss = None
        ce_loss = None

        if labels is not None:
            logits = logits.reshape(-1, self.group_size)
            labels = labels.to(logits.device).reshape(-1)  # bs
            ce_mask = ce_mask.to(logits.device).reshape(-1)
            ce_loss = (self.loss_fn(logits, labels) * ce_mask).mean()

            # distillation ----
            if teacher_logits is not None:
                teacher_targets = teacher_logits.reshape(-1, self.group_size)
                teacher_targets = torch.softmax(teacher_targets.detach() / temperature, dim=-1)
                distillation_loss = -torch.mean(torch.sum(torch.log_softmax(logits, dim=-1) * teacher_targets, dim=-1))
                loss = 0.5 * ce_loss + 0.5 * distillation_loss  # alpha = 0.5, beta = 0.5
            else:
                loss = ce_loss
```

Line by line:

1. `encode` returns one Yes minus No score per (row, candidate) pair, a flat vector.
2. `reshape(-1, self.group_size)` turns it into one row per query with `group_size` candidates (24 for the 14B, 16 for the 32B in the configs), so the positive competes directly with its own negatives.
3. `ce_loss` is ordinary cross-entropy toward the index of the true misconception, multiplied by `ce_mask` so individual rows can be excluded from the hard-label term (the repo does not show how the mask is filled).
4. The teacher block takes the 72B teachers' scores for the same group, divides by a temperature (0.95 in the configs), and turns them into a probability distribution over the candidates.
5. `distillation_loss` is cross-entropy between that distribution and the student's: the student is told not just which label is right but how plausible each wrong one is.
6. The final loss weights hard labels and soft labels equally.

The teachers were pointwise Qwen2.5-Math-72B and Qwen2.5-72B, trained on competition data only (QLoRA, about 80 GB of VRAM each in his setup) and ensembled to score the synthetic rows. That is the +0.044 step: the soft targets carry the boundary information the clusters were built to create.

**The 14B ablation**, reproduced from the writeup's table:

| Exp | 14B reranker | CV | Public | Private | Private gain |
|---|---|---|---|---|---|
| 1 | Baseline | 0.555 | 0.545 | 0.495 | |
| 2 | + few-shot examples | 0.580 | 0.559 | 0.531 | +0.036 |
| 3 | + distillation on synthetic data | 0.626 | 0.601 | 0.575 | +0.044 |
| 4 | + 24 negatives (from 16), 2x synthetic | 0.642 | 0.608 | 0.596 | +0.021 |
| 5 | + CoT on 50% of rows | **0.646** | **0.611** | **0.615** | +0.019 |

![The 1st place ablation ladder on private MAP@25](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-7.webp)

The ladder draws the same numbers to scale and continues past the 14B. What the table says:

- **Few-shot references (+0.036)** were trained in as optional: 0 to 2 reference examples in training, 1 or 2 at inference, so the model learns to use them when present and to reason alone when not. This was still competition data only.
- **Distillation (+0.044)** is the largest step and the one that put synthetic data to work. It also moved CV most (+0.046), so it is not a leaderboard artefact.
- **More negatives and more synthetic (+0.021)** confounds two changes in one row; the writeup does not separate them.
- **CoT (+0.019)** has the most lopsided split: +0.003 public against +0.019 private. Every step gained more on private than public, but this one almost only on private, a hint that reasoning text helps most on the unseen-heavy rows the private set held more of.
- CV rose at every step that private rose, which is the ConstructId split doing its job; it undersold the CoT step (+0.004 CV), so a CV-only decision might have dropped the reasoners.

The selected 14B config uses 2 shots and is named `cv646`, matching row 5. The 32B was "fine-tuned in exactly the same way" with a different seed (validation 0.663 against 0.646); he copied the best 14B settings rather than tuning it. Configs from the repo:

| Setting | 14B pointwise | 32B pointwise | 72B listwise |
|---|---|---|---|
| Method | LoRA r64, alpha 128, all linear | LoRA r64, alpha 128 | QLoRA (bitsandbytes) r64, alpha 128 |
| Group / labels | 24 per group | 16 per group | 5 options |
| Max length | 768 | 672 | 2,048 |
| Epochs | 1 | 1 | 1 |
| Distillation | teacher, temperature 0.95 | teacher, temperature 0.95 | on, temperature 1.0 |
| Learning rates | 1e-5 (A), 5e-5 (B) | 1e-5 (A), 5e-5 (B) | 1e-5 (A), 5e-5 (B) |
| Optimiser | AdamW8bit | AdamW8bit | AdamW8bit |

**Listwise 72B.** The final model sees all five candidates as options A to E, the three reasoners' texts, and reference examples, and answers with one letter. This is the prompt builder from [`ranker_dataset.py`](https://github.com/rbiswasfc/eedi-mining-misconceptions/blob/main/code/ranker_listwise/ranker_dataset.py), lines 67 to 96 (MIT licence); the system prompt on line 57 reads "Pick the misconception that explains the incorrect answer most specifically."

```python
            user_message += "A math problem is provided below together with the correct answer and an incorrect answer.\n\n"

            # optionally add topic
            if is_train:
                if rng.random() < 0.5:
                    user_message += f"Topic: {row['SubjectName']} - {row['ConstructName']}\n"
            else:
                user_message += f"Topic: {row['SubjectName']} - {row['ConstructName']}\n"

            user_message += f"Question: {row['QuestionText']}\n\nCorrect Answer: {row['CorrectAnswerText']}\nIncorrect Answer: {row['InCorrectAnswerText']}\n\n"

            if is_train:
                num_thoughts = rng.choice([0, 1, 2, 3])
                if num_thoughts > 0:
                    cot_list = [row["cot_7b"], row["cot_14b"], row["cot_32b"]]
                    selected_cots = rng.sample(cot_list, k=num_thoughts)
                    for cot in selected_cots:
                        user_message += f"Thought: {cot}\n\n"

            else:
                user_message += f"Thought: {row['cot_7b']}\n\n"
                user_message += f"Thought: {row['cot_14b']}\n\n"
                user_message += f"Thought: {row['cot_32b']}\n\n"
            user_message += "--\n"

            user_message += f"A list of {len(row['MisconceptionNameList'])} candidate misconceptions that may explain the incorrect answer:\n"
            for letter, misconception in zip("ABCDE", row["MisconceptionNameList"]):
                user_message += f"{letter}. {misconception}\n"

            user_message += "Which misconception explains the incorrect answer most specifically? (A, B, C, D, or E)"
```

Line by line:

1. The topic line (subject and construct) is dropped from half the training prompts, so the model cannot lean on it, and always included at test time.
2. The question block repeats the competition's three fields verbatim.
3. During training the prompt holds a random 0, 1, 2 or 3 of the reasoners' texts in random order; at test time it always holds all three. This is dropout over evidence: the model learns to use each narration and to survive without any.
4. The `--` separator closes the evidence; the candidates follow as lettered options.
5. The question asks for the *most specific* explanation, the same word the generation prompt stressed, because the confusable labels differ in specificity.

Scoring reads the log-probabilities of the tokens A to E for one generated token at temperature 0 and softmaxes them. Validation MAP@5 was 0.661, the best of all his rankers. Listwise models carry position bias, and the fix is to rerun with shuffled option orders; he did not, for time. The notebook also caps reference examples at 3 (`# keep max of 3 examples`), below the writeup's "up to 5".

**The final order is a blend, not the 72B alone.** The selected notebook picks the five candidates sent to the 72B by a 1:2 blend of the 14B and 32B softmax scores, and orders slots 1 to 5 by a 4:1 blend of the 72B and the 32B. Slots 6 to 8 come from the 14B and 32B blend, 9 to 25 from the 14B. The toy below sorts by each model alone, which is the writeup's description and the right first picture; the blends are a refinement worth knowing about.

**How a 72B fits on two T4s.** He says he "mainly followed" [a forum post by jagatkiran](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/550223) and used no special tricks. The selected notebook's engine call for the 72B (Apache 2.0, the Kaggle default for public notebooks):

```python
    llm = vllm.LLM(
        cfg.model.backbone_path,
        # quantization="awq",
        tensor_parallel_size=2,
        gpu_memory_utilization=0.99,
        trust_remote_code=True,
        dtype="half",
        enforce_eager=True,
        max_model_len=2048,
        disable_log_stats=True,
        cpu_offload_gb=8,
        swap_space=1,
        device="cuda",
        max_num_seqs=20,
        # enable_prefix_caching=True
    )

    sampling_params = vllm.SamplingParams(n=1, top_p=0.8, logprobs=20, max_tokens=1, temperature=0.0, skip_special_tokens=False)
```

1. The checkpoint `eedi-tutor-72b-cv661-dec7-awq` is already AutoAWQ 4-bit, so vLLM reads the quantisation from its config; the explicit flag is commented out.
2. `tensor_parallel_size=2` splits every layer across both T4s.
3. `dtype="half"`: T4s have no bfloat16, so activations run in fp16.
4. `cpu_offload_gb=8` is the line that makes it fit. In vLLM this is per GPU, so 16 GB of weights live in host RAM and stream in each forward pass. My arithmetic: 72.7B parameters at half a byte is already about 36 GB before group scales and the unquantised embedding and output tables, more than two 16 GB cards hold.
5. `enforce_eager=True` skips CUDA-graph capture, which would need memory the cards do not have; `max_model_len=2048` and `max_num_seqs=20` bound the KV cache.
6. `max_tokens=1` with `logprobs=20`: the model generates exactly one token, and the scores for A to E are read from its log-probabilities.

The cost shows in a notebook comment: 16 rows with 6-way shuffle TTA, 96 prompts, took 4:45 without prefix caching and 3:54 with it, about 2.4 to 3 seconds per prompt. TTA would have multiplied the 72B's time by six in a run that already used about 510 of the 540 minutes.

**Quantisation with task calibration.** All rankers and reasoners were AutoAWQ 4-bit (group size 64, zero point, GEMM kernels), calibrated on a subset of each model's own training data (1,024-token samples for the pointwise models and reasoners, 1,600 for the listwise one); the calibration sets are [on Hugging Face](https://huggingface.co/datasets/rbiswasfc/eedi-awq-calibration). The writeup measured the choice on one 32B reranker:

| 32B reranker | MAP@25 | Top-1 accuracy |
|---|---|---|
| bf16 | 0.654 | 0.525 |
| AWQ, Pile calibration | 0.649 | 0.518 |
| AWQ, task calibration | 0.652 | 0.526 |

Task calibration recovered 0.003 of the 0.005 that generic calibration lost, and top-1 matched bf16. Small, but free, and it applies to every quantised ranker. The [weight-only quantisation post](/blog/machine-learning/edge-ai/llm-quantization-weight-only-gptq-awq) explains why AWQ's calibration data decides which channels it protects.

**Why the cascade worked here.** MAP@25 with one truth pays most for slot 1, and the confusable labels are exactly the ones that survive to the top 5, so the most expensive judgement goes where the metric pays most and the labels are hardest to separate. The 72B's rich context is affordable only because there are five options.

**Assessment.** The 32B and 72B together carry +0.023 private, smaller than distillation alone. Second place also ran a 72B (plus Llama-3.3-70B) behind a sliding-window listwise 14B; 6th place found its 72B no better than its 32B. The difference I read in the ablations is that 1st place's 72B arrived with evidence the others lacked (three distilled narrations), and was asked a five-way question rather than scoring a long list. The pointwise-with-distillation 14B is the piece I would copy first; the 72B is a competition finisher that needs exactly this hardware trick to exist.

### A toy version of the cascade

An illustrative toy, not the team's code: MAP@25 as in the figure, and the winner's stitching of three rerankers into one list.

```python
# Illustrative toy, not any team's code: MAP@25 with one correct label,
# and the 1st-place way of stitching three rerankers into one 25-item list.

def map_at_k(ranked_lists, truths, k=25):
    total = 0.0
    for ranked, truth in zip(ranked_lists, truths):
        top = list(ranked[:k])
        total += 1.0 / (top.index(truth) + 1) if truth in top else 0.0
    return total / len(truths)

def cascade(candidates, s14, s32, s72, keep14=8, keep32=5):
    """candidates: retriever output. s14/s32/s72: id -> score per reranker."""
    by14 = sorted(candidates, key=lambda m: -s14[m])   # 14B scores everything
    by32 = sorted(by14[:keep14], key=lambda m: -s32[m])  # 32B sees the top 8
    by72 = sorted(by32[:keep32], key=lambda m: -s72[m])  # 72B orders the top 5
    return by72 + by32[keep32:] + by14[keep14:]          # slots 1-5, 6-8, 9+

# The four rows of the MAP@25 figure: truth at rank 1, 2, 5, and missing.
rows = [list(range(100, 125))] * 4
truths = [100, 101, 104, 999]
print("toy MAP@25:", round(map_at_k(rows, truths), 3))

# One row: the true misconception (id 7) sits 7th in retriever order.
cands = list(range(1, 33))
s14 = {m: 1.0 / m for m in cands}; s14[7] = 0.30   # 14B lifts it to 4th
s32 = {m: 0.0 for m in cands}; s32[7] = 1.0        # 32B puts it 1st
s72 = {m: 0.0 for m in cands}; s72[7] = 1.0        # 72B keeps it 1st
final = cascade(cands, s14, s32, s72)
print("retriever rank:", cands.index(7) + 1,
      "| after 14B:", sorted(cands, key=lambda m: -s14[m]).index(7) + 1,
      "| final:", final.index(7) + 1, "| list length:", len(final[:25]))
```

```console
toy MAP@25: 0.425
retriever rank: 7 | after 14B: 4 | final: 1 | list length: 25
```

Moving one truth from rank 7 to rank 1 lifts that row from about 0.14 to 1.0, and the expensive model looked at only five candidates.

The real notebook differs from the toy in one way worth knowing: as described above, slots 1 to 5 are ordered by a 4:1 blend of the 72B and 32B scores and chosen by a 1:2 blend of the 14B and 32B, not by one model each.

### Validation: the split that matched the test

He began with five folds on **QuestionId**, which was too optimistic (a large gap to the leaderboard), tried GroupKFold on **SubjectId**, too pessimistic, and settled on GroupKFold on **ConstructId**, which kept the validation and leaderboard gap narrow and correlated well up to about 0.62 public. The split was made on competition data first; synthetic data sat in its own fold 99, always in training. During development he trained on folds 1 to 4 and validated on fold 0; final models refit on everything with the same hyperparameters ([fold notebook](https://www.kaggle.com/code/conjuring92/eedi-fold-split-5folds)). Sixth public, 1st private is what a well-chosen split looks like from outside.

**Assessment.** My reading of why ConstructId sits between the two failure modes: a construct ("factorise a quadratic") shares misconceptions within itself but rarely across, so a held-out construct resembles a test question about labels you have seen less of. Fifth place chose SubjectId and 6th place weighted seen and unseen rows equally; all three got the same thing, a validation that contains unseen labels in the proportion the test does.

### What did not work, and what he never tried

| Idea | Stage | Outcome (writeup or comments) |
|---|---|---|
| One-label prompts, no references, no curation | Synthetic data | Violated accuracy, diagnostic power, resolution and diversity |
| Iterative hard-negative mining, de-noised by the reranker | Retriever | Did not improve long-tail recall |
| Hard negatives and reranker distillation | Retriever | Raised MAP@25 (Model 4) but not recall@32, so not shipped |
| Cross-device negatives, SubjectId-grouped batches | Retriever | No gain |
| Bidirectional attention, NV-Embed-v2 style | Retriever | No gain |
| LoRA merging ("continuous fine-tuning" with Mergekit) | Rerankers | No gain |
| QwQ-32B-Preview, fine-tuned like the 32B | Rerankers | Worse than Qwen2.5-32B |
| Shuffled-option TTA for the 72B | Inference | Not run, time |
| Recovery adapters for quantised models, full fine-tuning | All | On the hypothesis list, not tried |
| 14B trained on synthetic data without teacher labels | Reranker | Not tried |

Most failures sit in the retriever, where he tried the most and accepted the least.

### Compute and time

- **Training:** 2x H100 (80 GB SXM or 94 GB NVL) rented on vast.ai, Hugging Face accelerate with DDP, bf16, `torch.compile`, flash-attention 2.6.3, LoRA rather than QLoRA wherever memory allowed, sequence lengths padded to multiples of 8. The 32B (LoRA) and the 72B models (QLoRA) each needed about 80 GB.
- **Iteration speed:** a full 14B reranker run took about 5 hours; he rarely ran one, because half a run already told him the answer, and did most experiments on 7B models. The 32B was never tuned separately. "Key is to keep experiment setup as lean as possible."
- **Inference:** the selected submission took about 510 minutes of the 540 allowed on two T4s: two 4-bit retrievers, three reasoners, 14B, 32B and 72B rerankers, all through vLLM with tensor parallelism of 2. Model names carry dates from 4 to 7 December, so the final stack was frozen in the last week. A few late submissions timed out; none ran out of memory.
- **API spend:** Claude 3.5 Sonnet for about 12.2k raw questions and the reasoning texts, GPT-4o for judging. The writeup reports no cost.

### Assessment

The win came from data and distillation, not from the 72B. Reading the ablations end to end: few-shot references, teacher distillation on cluster-generated data, more negatives and reasoning text took one 14B from 0.495 to 0.615 private, already above 2nd place's final 0.605; the 32B and 72B added 0.023 on top. Of the 0.143 total reranker gain over the 14B baseline, the bigger models are 16%.

Against the other top teams, three choices stand out. **Generation for clusters, with a never-seen quota**, wrote the hard negatives the test was full of; 3rd place's leaderboard-probed boost and 4th place's unseen-only slots with seen-label down-weighting attacked the same unseen-label problem at ranking time, and both landed 0.036 or more behind. **Teacher soft labels instead of the generator's hard labels** let him use synthetic data that he did not trust enough to train on directly; 6th place reported synthetic rows "did not work" for its reranker. **Recall over MAP at the head of the funnel** is the quiet one: he shipped the retriever that scored worse on the leaderboard because it left fewer truths behind.

How fragile is it? The clustering needs a working reranker first (its input is reranker out-of-fold predictions), so this is a second-iteration technique, and the 72B depends on a memory trick that leaves no headroom: 510 of 540 minutes and a few time-outs. How transferable? Very, minus the 72B. The cluster-then-generate-then-teacher-label loop applies to any classifier over a large, partly unseen label set with near-duplicate labels, which describes most taxonomy tagging in industry. The [distillation post](/blog/machine-learning/edge-ai/distilling-llms-and-reasoning) covers the rationale-distillation half in general form.

## Second and third place

Second and third finished 0.0023 apart on private, and they got there by opposite routes. CQYR spent compute: three retrievers, three listwise rerankers up to 72B, well over ten H100-days of retriever training alone. Waseda Pochi spent two submissions: a modest pipeline plus one multiplier set by probing the leaderboard. Both are worth reading closely, because between them they bracket the whole competition, model scale on one side and label prior on the other.

### 2nd: CQYR, the listwise sliding window

Four members: Yohei Okuyama (yokuyama, team lead, reranker training), Qihang Wang (wangqihanginthesky), Kazuhito Yonekawa (copasta) and Lihang Hong (honglihang, who wrote the [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/cqyr-2nd-place-solution)). Private 0.60480 from public 8th (0.62947). Unusually for this competition they published almost everything: [training code for every stage](https://github.com/wangqihanginthesky/Eedi_kaggle) (the repo has no licence file) and the [inference notebook](https://www.kaggle.com/code/honglihang/2nd-place-inference-code), which is where the exact weights and window offsets below come from. The pipeline has five parts: enrich the inputs, enrich the labels, generate synthetic rows, retrieve, rerank in two overlapping windows.

#### Enrich the inputs: parent subjects and a chain of thought

**What.** Two additions to every (question, wrong answer) row. First, a parent subject: the `subject_metadata.csv` from the [NeurIPS 2022 Eedi challenge](https://codalab.lisn.upsaclay.fr/competitions/5626) uses the same SubjectIds and names, so a FAISS lookup attached the subject hierarchy (subject, topic, subtopic) to train and test. Second, a chain of thought: Qwen2.5-32B-Instruct-AWQ, prompted as "an excellent math teacher", explains "the mistake step by step briefly" and "the misunderstanding behind the wrong answer at conceptual level", without giving the right method.

**Why it worked here.** The question text says what was asked; the wrong answer says what the student did; neither names the misconception. The CoT turns the row into a sentence that looks like a misconception description, which is what the retriever and reranker must match against. The team says the CoT prompts "greatly improved reranking performance" but gives no number. On the parent subject, Lihang Hong was candid in the [comment thread](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551651): the gain for retrieval is probably "marginal", since their Qwen retrievers never used it; its real job was to feed the CoT, the reranker and synthetic generation.

**Assessment.** The CoT is the cheaper cousin of 1st place's distilled reasoning, and it has a cost the team measured: adding it doubles the inference time of a 14B or 32B retriever, so only the Linq-Mistral retriever and the rerankers read it. That is a reasonable split. A reranker sees ten candidates per row, so a longer prompt costs little; a retriever has to embed every row against every label, so every extra token is paid in full.

#### Enrich the labels: explanations written offline

**What.** Each of the 2,587 misconception names was expanded into a detailed explanation by an LLM, and the retriever embedded the expanded text. Llama-3.1-70B-Instruct and Qwen2.5-72B-Instruct explanations beat gpt-4o-mini's.

**Why it worked here.** Misconception names are short and many differ by one word ("adds the denominators" against "adds the numerators and the denominators"). A paragraph gives the embedder more surface to separate them. Label embeddings are computed once, before submission, so the enrichment is free at inference time.

**Assessment.** The writeup credits "misconception augmentation" with a 2 to 4% retriever lift, without a table. Of everything in CQYR's stack this is the most transferable idea: whenever the label set is small, fixed and terse (product categories, error codes, ICD codes), spend frontier-model tokens once on the labels rather than on every query.

#### Three generations of synthetic questions

**What.** The same four steps, run three times: an LLM writes a question for a target misconception from few-shot examples; Qwen-Math solves it for the correct answer; Qwen-Math solves it again "under the constraint of the misconception" for the wrong answer; gpt-4o-mini scores the row 1 to 5 and rows scoring 2 or less are dropped. Generation 1 used random train few-shots, Generation 2 used few-shots with the same misconception from train plus Generation 1, and Generation 3 adapted a prompt from a [Preferred Networks blog post](https://tech.preferred.jp/ja/blog/llm-synthetic-dataset-for-math/) with two random few-shots from all earlier data. The repo's dated notebooks put the three generations between 4 and 17 November 2024.

**Why it worked here.** Solving twice is the clever part. The writer model only has to invent a plausible question; the wrong answer is then derived by a math model that commits the misconception on purpose, so the wrong answer and the label agree by construction. The quality filter removes rows where that went wrong.

**Assessment.** The retriever table below is the only measurement, and it is mixed: Generation 3 moved the 14B retriever from 0.479 to 0.485 private but from 0.507 to 0.492 public. With the public board scoring about 190 of the roughly 685 test questions, both moves are inside noise. Compare 1st place, which generated in clusters of confusable misconceptions, and 4th, which put 100 train questions in each prompt: CQYR's design ensures each synthetic row is internally consistent, but does not specifically target the labels the model confuses or never saw.

#### Retrievers: three cheap models beat one expensive one

**What.** Two training pipelines. Pipeline 1 fine-tuned Linq-AI-Research/Linq-Embed-Mistral with an ArcFace head over the 2,587 classes (LoRA, scale 20.0, margin 0.3, lr 4e-5, 5 folds, CoT as input; [config](https://github.com/wangqihanginthesky/Eedi_kaggle/blob/main/src/3.retrieval/Pipeline1/Linq-Embed-Mistral/training/config/e032-mistral-synthetic-gen1-gen2-gen3.yaml)). Pipeline 2 fine-tuned Qwen2.5-14B, Qwen2.5-32B and QwQ-32B-Preview with sentence-transformers' `CachedMultipleNegativesRankingLoss`, LoRA r=64, alpha=128 on all seven projection matrices, last-token pooling (it beat mean pooling for Qwen), 10 epochs, batch 32, bf16 ([training script](https://github.com/wangqihanginthesky/Eedi_kaggle/blob/main/src/3.retrieval/Pipeline2/Qwen2.5-14B/step1_train_retriever_exp016.py)). Training was expensive: about 2 days of H100 time for the 14B on Generations 1 and 2, 3 days on all three, 5 days each for the 32B and QwQ.

Their single-retriever table ([writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/cqyr-2nd-place-solution)):

| Retriever | Synthetic data | Private | Public | Inference time |
| --- | --- | --- | --- | --- |
| Linq-Embed-Mistral | Gen 1+2+3 | 0.461 | 0.484 | 50 min |
| Qwen2.5-14B | Gen 1+2 | 0.479 | 0.507 | 45 min |
| Qwen2.5-14B | Gen 1+2+3 | 0.485 | 0.492 | 45 min |
| Qwen2.5-32B | Gen 1+2+3 | 0.495 | 0.536 | 140 min |
| QwQ-32B-Preview | Gen 1+2+3 | 0.500 | 0.531 | 140 min |

The submitted retriever was a concatenation ensemble of Linq-Mistral (weight 0.36) and two independently trained Qwen2.5-14B models, one by copasta and one by Lihang Hong (0.32 each, from the inference notebook): **0.513 private, 0.530 public.**

**Why it worked here.** Read the time column. The 32B and QwQ were the best single models, but each costs 140 minutes. The three-model ensemble also costs about 140 minutes run back to back (50 + 45 + 45) and scores 0.513, above every single model, including QwQ at 0.500. Diversity bought more than size at a fixed budget: an ArcFace classifier over a CoT input and two contrastive Qwen models make different mistakes, and averaging their similarity scores cancels some of them. Dropping the 32B also left room for the 72B reranker, which (see below) was worth far more.

**Assessment.** QwQ-32B-Preview as a retriever (0.500 private) is a result worth remembering, since 1st, 5th and 7th found QwQ useless as a reranker. The retriever ensemble is solid but not special; the winner's single 14B retriever, trained on better-targeted synthetic data, did the same job. Where CQYR stands apart is the next stage.

#### The listwise reranker and its two windows

**What.** A listwise reranker sees the row plus a lettered list of candidate misconceptions (A, B, C and so on) and emits **one token**, the letter of the best candidate; the probability of each letter is that candidate's score. Training used QLoRA (nf4, double quantisation, LoRA r=64, alpha=32, dropout 0.05, all seven projections), lr 3e-4, effective batch 16, one epoch per pass, on 22,000 records: about 8,000 from train and 14,000 synthetic. The writeup's "8,000 records of training data (2 epochs)" already counts both passes, since the parquet files in the repo hold 4,370 train rows and 14,166 synthetic ones. Negatives came from a fine-tuned stella_en_400M_v5 plus TF-IDF. The list length varied per training prompt: the writeup says top 3, 5, 15 and 25, the released training code samples from 5, 10, 15 or 25. Training took about 2 hours on one H100 for the 14B and about 8 hours for the 72B. The code built on the [atmaCup 17 first-place QLoRA listwise solution](https://www.guruguru.science/competitions/24/discussions/21027ff1-2074-4e21-a249-b2d4170bd516/).

At inference the rerank runs twice over overlapping slices of the retrieved list:

- **Window 1:** Qwen2.5-14B re-sorts the candidates at ranks 8 to 17.
- **Window 2:** a blend of Qwen2.5-72B (weight 0.4), Llama-3.3-70B (0.3) and Qwen2.5-14B (0.3) re-sorts ranks 1 to 10.

Reversed-order TTA, averaging a prompt with its candidate list reversed, gave "a slight boost" on some models according to the writeup; in the published notebook those reverse calls are commented out, so it is not clear the final submission used it.

![2nd place: the two overlapping windows walked through on one row, and the team's ablation](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-24.webp)

The top strip follows one illustrative row whose correct misconception starts 13th, is lifted to 8th by the 14B window and to 1st by the blended window; the bottom chart plots each ablation row's private and public score side by side.

The team's ablation ([writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/cqyr-2nd-place-solution)), all rows on top of the 0.513 retriever ensemble:

| Window 2 rerankers | Window 1 (ranks 8 to 17) | Private | Public |
| --- | --- | --- | --- |
| none | no | 0.513 | 0.530 |
| Qwen2.5-14B | no | 0.568 | 0.583 |
| Qwen2.5-72B | no | 0.593 | 0.582 |
| 14B + 72B + Llama-3.3-70B | no | 0.596 | 0.609 |
| 14B + 72B + Llama-3.3-70B | Qwen2.5-14B | **0.604** | 0.622 |

**Why it worked here.** Four readings of that table.

1. **The rerank stage is most of the score.** Retrieval to final is +0.091 private. The 14B alone already buys +0.055, because a listwise model sees near-duplicate labels side by side and can pick the one that matches the CoT, which an embedding similarity cannot.
2. **The 72B is the biggest step after the first reranker, and only private shows it.** Swapping the 14B for the 72B is +0.025 private and -0.001 public. The team saw the public number, saw their validation, and wrote that "we trusted the validation scores". On 28% of the test the 72B looked useless; on the other 72% it was the largest gain after the 14B itself.
3. **The blend helps public more than private.** Adding the 14B and Llama-70B to the 72B is +0.027 public but only +0.003 private. Either the blend happened to suit the public slice, or the 72B was already doing most of what the others could do. The private number says the second.
4. **Window 1 is a cheap recall fix.** A 14B pass over ranks 8 to 17 adds +0.008 private, +0.013 public. Its job is to rescue candidates the retriever placed just outside the top 10, so the big models get to see them. The team found that running windows repeatedly beat simply widening the big model's list, which would have cost 72B time on candidates that are mostly wrong. The writeup's reference for ranking a small set per prompt is the [setwise ranking paper](https://arxiv.org/abs/2310.09497).

#### Getting a 72B onto two T4s

**What.** After QLoRA training, the adapter was merged into the 72B and the merged model quantised to 4 bits with [intel/auto-round](https://github.com/intel/auto-round) (4 bits, group size 128, symmetric, calibrated on 512 training prompts at sequence length 256, 500 iterations). Qwen2.5-72B's MLP intermediate size of 29568 does not split cleanly across two GPUs at that group size, so they padded it to 29696 first, following the [Qwen GPTQ troubleshooting note](https://qwen.readthedocs.io/en/latest/quantization/gptq.html#troubleshooting). Inference ran in vLLM with tensor parallelism 2 and [prefix caching](/blog/machine-learning/model-serving/prefix-caching-and-radixattention), which saved about 10% of runtime, since the reranker prompts share long common prefixes. They credit [jagatkiran's thread](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/550223) on running 70B-class models on 2x T4.

**What the merge-then-quantise step cost.** Asked by ktr in the comments, Lihang Hong gave the number: offline CV fell from 0.7011 to 0.6988. A 0.002 loss to fit a model that is worth 0.025 is an easy trade.

The scoring trick fits in a few lines. This is from the [inference notebook](https://www.kaggle.com/code/honglihang/2nd-place-inference-code) (Kaggle notebooks are released under Apache 2.0):

```python
class DigitLogitsProcessor(LogitsProcessor):
    def __init__(self, tokenizer):
        self.allowed_ids = KEEP
        
    def __call__(self, input_ids: List[int], scores: torch.Tensor) -> torch.Tensor:
        scores[self.allowed_ids] += 100
        return scores
```

1. `KEEP` is defined earlier in the notebook as the token ids of the option letters in the prompt.
2. vLLM calls the processor once per generated token with the raw logits over the whole vocabulary.
3. Adding 100 to the letter logits makes every other token effectively impossible, so the single generated token is always a valid option letter, and the top log-probabilities vLLM returns are all letters.
4. Those log-probabilities, normalised per row, become the candidate scores. The model's language-modelling head *is* the classifier.

Elsewhere the notebook splices window 1 back into the list with `row_base[7:7+rerank_top_n_1st] = row_rerank[:rerank_top_n_1st]`: Python's zero-based slice 7:17 is ranks 8 to 17. The team tried a classification head instead and reported that "the results were not satisfactory" and it was hard to serve in vLLM; they suggest the logit-bias approach "could become a paradigm in future competitions". On the training side, the released `make_prompt` (the repo has no licence, so this is a paraphrase) draws a list length from 5, 10, 15 or 25, takes that many retrieved candidates, swaps the gold label into a random slot if retrieval missed it, shuffles, and assigns letters; the target is the gold's letter. Random length and random position stop the model from learning "the answer is usually A" or "lists are always 10 long".

#### What did not work, and what they left on the table

- A classification-head reranker: worse, and awkward in vLLM.
- gpt-4o-mini label explanations: lost to the 70B-class explanations.
- The 32B and QwQ retrievers: better alone, cut for time.
- CoT in the Qwen retrievers: cut, it doubled inference time.
- A 32B reranker: its windows are still in the final notebook, commented out.
- On the final day they swapped Llama-70B for Nexusflow/Athene-V2-Chat; it scored 0.609 on the leaderboard but the submission timed out. The writeup does not say which board, so it cannot be compared with the 0.604 private they finished on.

**Assessment.** CQYR's gain lives in the reranker: +0.091 of their final score is the two-window stack, and +0.025 of that is the decision to put a 72B in the window 2 seat against a flat public score. The pipeline is a near-copy of the winner's shape (a cheap retriever, then larger rerankers on shorter lists), and the 0.034 gap to 1st has two visible sources. First, MTH 101's synthetic data was aimed at confusable and unseen misconceptions, while CQYR's three generations were aimed at consistency. Second, MTH 101 ran a cascade of three rerankers with a 72B on only the top 5, while CQYR's 72B shared a blend with a 14B. Against 3rd place, CQYR spent well over ten H100-days on retriever training alone to finish 0.0023 ahead of a solo entry that spent two submissions on a multiplier. What transfers to real work: label enrichment, the logit-bias single-token reranker, merge-then-quantise with an error budget you measure, and above all, the habit of trusting a well-built validation set over 28% of a leaderboard.

### 3rd: Waseda Pochi, the magic boost

Yi-Chia Chen (Kaggle user threerabbits), solo, a student on an NTU and Waseda double degree. He led the public board at 0.67081 and finished 3rd private at 0.60248. The [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/waseda-pochi-3rd-place-solution-with-magic-boost) is short and the [inference notebook](https://www.kaggle.com/code/threerabbits/eedi-11-21-myq14b-q32b-rerank-mod-novel-local-suf) fills in the mechanics. There is no repo, no training code, no CV numbers and no compute budget; what follows is everything published.

#### The base: borrowed retriever, 32B reranker with six LoRAs

**What.** Retrieval: the writeup names anhvth226's public Qwen-14B embedder ensembled with a Qwen-14B embedder he trained with FlagEmbedding, then says his self-trained retriever "was pretty bad and removing it actually improved the score". The linked notebook averages four fold-trained Qwen2.5-14B-AWQ embedders with anhvth226's model counted twice, and keeps the top 35. Reranking: Qwen2.5-32B-Instruct-AWQ in vLLM with **six LoRAs** (one trained on all data, four cross-validation folds, one with about 2,000 GPT-4o-mini synthetic rows), probabilities averaged. Each LoRA saw the 35 candidates coded 1 to 9 then A to Z, trained with trl's SFTTrainer to emit one code; in the comments he says he trained the LoRAs directly on the AWQ weights because he lacked the VRAM for the full-precision model. A time guard stops adding LoRAs once less than 50 minutes of the 8 h 50 min budget remains. This base scored **0.590 public, 0.564 private**.

**Why it worked here.** Six LoRAs on one quantised base cost one 32B in GPU memory: vLLM swaps adapters, so the ensemble pays in time, not in memory. It is the cheapest ensemble available on two T4s.

**Assessment.** 0.564 private would have placed around 13th. The synthetic LoRA's gain was "not very significant", which agrees with 6th place and disagrees with 1st and 4th; the difference is probably that 2,000 untargeted rows from a small model cannot do what 1st place's clustered 10.6k Claude rows did. The base is competent and unremarkable. Everything that put him on the podium came after it.

#### The probe: two submissions that measured the label prior

**What.** He counted more than 900 misconceptions in `misconception_mapping.csv` that never appear in train, and read a [forum finding](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/550875) that the test had many unseen subjects. On the second-to-last day he spent two submissions on a probe, each predicting **one** misconception per row:

| Probe submission | Public MAP@25 |
| --- | --- |
| Top-1 restricted to misconceptions seen in train | 0.154 |
| Top-1 restricted to misconceptions never seen in train | 0.444 |

From those two numbers he guessed the test was "roughly 1:3" seen to unseen.

**Why it worked here.** With a single prediction per row, MAP@25 is just the share of rows whose top-1 is right. So 0.154 is (share of rows with a seen label) times (accuracy on those rows), and 0.444 is the same for unseen. If accuracy is similar on both groups, the ratio of scores is the ratio of shares: 0.154 to 0.444 is 1 to 2.9. That assumption is shaky in one known direction: a model trained only on seen labels is probably *more* accurate on seen rows, which would make the true unseen share even larger than 75%. Either way the conclusion holds: most test rows carry a label the model never trained on.

**Assessment.** This is the most information per submission anyone extracted in the competition. It is also a public-board measurement, made on 28% of the test, while most teams below 5th validated on a QuestionId split, which by 6th place's count holds only about 20% unseen labels.

#### The boost: one multiplier, tuned to the prior

**What.** Multiply the reranker's probability of every unseen candidate by a constant, raising the constant until more than 75% of rows have an unseen top-1. The boost only reorders the 35 reranked candidates; it cannot pull in a label the retriever missed.

![3rd place: from probe scores to a prior, the boost curve on a toy, and the real leaderboard steps](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-25.webp)

The left panel shows the two probe scores, the middle panel shows on the toy below how the unseen top-1 share and MAP@25 move as the multiplier grows, and the right panel shows the three real leaderboard steps with their deltas.

The loop, from cell 45 of the [inference notebook](https://www.kaggle.com/code/threerabbits/eedi-11-21-myq14b-q32b-rerank-mod-novel-local-suf) (Apache 2.0 as a public Kaggle notebook; blank lines removed):

```python
TARGET_NOVEL_FIRST_RATE = 0.75
novel_bonus = 1.0
while True:
    mod_pred_probs = []
    for i_question, (preds, probs) in enumerate(zip(all_preds, all_pred_probs)):
        pps = []
        for i_mis, (pred_id, prob) in enumerate(zip(preds, probs)):
            if pred_id in novel_mis_set:
                pps.append([pred_id, prob * novel_bonus])
            else:
                pps.append([pred_id, prob])
        mod_pred_probs.append(pps)
    mod_pred_probs = [
        sorted(pps, key=lambda x: x[1], reverse=True) for pps in mod_pred_probs
    ]
    first_novel_rate = np.mean([pps[0][0] in novel_mis_set for pps in mod_pred_probs])
    print(f'Bonus ratio: {round(novel_bonus, 2)}, first rate {first_novel_rate}')
    if first_novel_rate > TARGET_NOVEL_FIRST_RATE:
        print('Done')
        break
    elif novel_bonus > 100.0:
        print('Extreme high bonus (>100), cant find enough novel')
        break
    else:
        novel_bonus += 0.02
```

1. `novel_mis_set` (built in an earlier cell) holds every misconception id that never appears in train's four answer columns.
2. For each row, `all_preds` and `all_pred_probs` are the 35 reranked candidates and their averaged LoRA probabilities.
3. Unseen candidates get their probability multiplied by `novel_bonus`; seen ones are untouched.
4. Each row is re-sorted by the modified probability.
5. `first_novel_rate` is the share of rows whose new top-1 is unseen.
6. Stop once that share passes 75%; give up if the multiplier exceeds 100; otherwise add 0.02 and try again.

Note what the loop does *not* use: labels. It tunes the constant on the test set's own predictions, to match a prior measured on the leaderboard. That is why it works on hidden test rows, and also why nothing in it can tell you whether the prior was right.

The score progression ([writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/waseda-pochi-3rd-place-solution-with-magic-boost)):

| Stage | Public | Private |
| --- | --- | --- |
| Retrieval + 32B reranker, 6 LoRAs | 0.590 | 0.564 |
| + unseen boost to 75% unseen top-1 | 0.658 | 0.600 |
| + candidate order shuffled for the reranker | 0.670 | 0.602 |

**Why it worked here.** The boost alone was **+0.036 private** (0.564 to 0.600) and +0.068 public; shuffling added the last 0.002 private. A reranker trained only on seen positives gives seen labels a systematic head start, and one multiplier removes most of that bias at once. The public gain is nearly double the private one, which is the signature of a constant chosen on the public slice: some of the public jump was fit, but most of it was real, and it transferred.

A toy shows both the gain and the risk:

```python
# Illustrative toy, not any team's code: a label-prior shift and the
# "boost unseen labels until 75% of top-1 picks are unseen" correction.
import numpy as np

rng = np.random.default_rng(0)
n_rows, n_labels = 2000, 300
unseen = np.zeros(n_labels, bool); unseen[100:] = True   # 200 of 300 unseen

# Test truth: 75% of rows have an unseen misconception (the 3rd-place guess).
truth = np.where(rng.random(n_rows) < 0.75,
                 rng.integers(100, 300, n_rows), rng.integers(0, 100, n_rows))

# A reranker trained on train data: signal on the truth, plus a bias toward
# labels it has seen (those are the only positives it ever trained on).
logits = rng.normal(0, 1, (n_rows, n_labels)) + np.where(unseen, 0.0, 1.0)
logits[np.arange(n_rows), truth] += 2.5
probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)

def map25(p):
    order = np.argsort(-p, 1)[:, :25]
    hit = order == truth[:, None]
    return (hit / np.arange(1, 26)).sum(1).mean()

def boost(p, target=0.75):
    c = 1.0
    while (unseen[np.argmax(p * np.where(unseen, c, 1.0), 1)]).mean() < target:
        c *= 1.05
    return p * np.where(unseen, c, 1.0), c

print(f"top-1 unseen share before: {unseen[probs.argmax(1)].mean():.2f}")
boosted, c = boost(probs)
print(f"boost factor c = {c:.2f}")
print(f"MAP@25 before {map25(probs):.3f}  after {map25(boosted):.3f}")

# Same boost, but the guess was wrong: only 25% of test rows are unseen.
truth = np.where(rng.random(n_rows) < 0.25,
                 rng.integers(100, 300, n_rows), rng.integers(0, 100, n_rows))
logits = rng.normal(0, 1, (n_rows, n_labels)) + np.where(unseen, 0.0, 1.0)
logits[np.arange(n_rows), truth] += 2.5
probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
print(f"wrong prior: MAP@25 before {map25(probs):.3f}  after {map25(boost(probs)[0]):.3f}")
```

```console
top-1 unseen share before: 0.20
boost factor c = 3.23
MAP@25 before 0.373  after 0.493
wrong prior: MAP@25 before 0.533  after 0.388
```

When the prior is right, a model biased toward seen labels picks an unseen top-1 only 20% of the time, and the boost lifts the toy's MAP@25 from 0.373 to 0.493. When the guessed prior is wrong, the same boost drops it from 0.533 to 0.388. The toy grows the multiplier by 5% per step for brevity; the real loop adds 0.02 per step, and on this toy it stops at 3.20 with the same MAP@25 to two decimals. Sweeping the multiplier on the toy also shows the shape in the figure's middle panel: MAP@25 climbs quickly up to a share of about 65% unseen, is flat between roughly 70% and 85%, and only then starts to fall. So the exact target matters less than getting the direction and rough size of the prior right. The correction is only as good as the probe, and the probe was run on 28% of the test.

#### Shuffled candidate order

**What.** Each LoRA saw the 35 candidates locally shuffled, each moving at most 5 positions (`local_shuffle_with_mapping(top_mis_id, max_distance=5)` in the notebook), with the probabilities mapped back to the original ids before averaging.

**Why it worked here.** A listwise reranker has a position bias: candidates near the top of the prompt get picked more often because the retriever usually put the answer there in training. A different local shuffle per LoRA turns six identical views into six slightly different ones, a cheap form of test-time augmentation. +0.002 private, +0.012 public.

**Assessment.** Small and real enough to keep, comparable to CQYR's reversed-order TTA that gave "a slight boost". Neither team measured it on validation.

**Assessment.** Waseda Pochi's podium is a post-processing result: +0.036 of the final 0.602 came from one constant, on a base that was 13th-place quality. Two other top-10 teams did versions of the same thing. 4th place multiplied seen-label scores by 0.40 (the same as a fixed 2.5x multiplier on unseen ones) and also reserved candidate slots for unseen labels; 7th ran an iterative unseen boost and fell from public 2nd to private 7th. The winner did no post-hoc boost at all: MTH 101 built unseen labels into training with ConstructId folds and synthetic questions for them, so the model's own scores were already closer to calibrated. That is the transferable lesson. A prior correction is a legitimate tool when a label distribution shifts between training and deployment (new product categories, a new disease code release), but in production you estimate the prior from labelled samples of the new traffic, not from a scoreboard. Yannan Chen's comment under the writeup, "maybe not what the Eedi host wants to see as a solution", is fair as a statement about the model and unfair as a statement about the insight: the probe found the single most important fact about the test set, and it took two submissions.

## Ranks 4 to 10, one by one

For each team: what they built, how it ran, why it fit this data, and what it bought.

### 4th: takoi & charmq & kami, every stage tuned for unseen labels

**What.** The team assumed most test misconceptions would be absent from train and built for that at four points: the query text, the negatives, the candidate list and the final scores. They published more than most: a [Kaggle writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/takoi-charmq-kami-4th-place-solution) with an author Q&A in its comments, two MIT-licensed repos ([takoi's](https://github.com/TakoiHirokazu/kaggle-Eedi-4th-solution) with the 14B retriever and the reranker folds, [charmq's](https://github.com/charmq00/kaggle_eedi_public) with the 32B retriever, the synthetic-data generator and the third reranker), and a 29-slide Japanese [talk deck](https://speakerdeck.com/rist/4th-place-solution-eedi-mining-misconceptions-in-mathematics) from Rist that explains the reasoning behind each choice.

![4th place: unseen-only slots and the x0.40 seen-label factor](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-11.webp)

The figure above shows the two inference-time levers: a candidate list with reserved slots for unseen misconceptions, and a factor that shrinks the scores of seen ones.

#### The premise, in numbers

The slides open with the count that drove everything. Of the 2,587 misconceptions in the mapping file, **1,604 appear as a positive in train and 983 never do**; the 4,370 labelled (question, wrong answer) pairs come from 1,869 questions. A model trained only on train positives has never been told that any of those 983 labels is ever correct, and every stage of a retrieve-then-rerank stack inherits that silence. Validation followed the common recipe, GroupKFold by QuestionId with 5 folds, but the team also scored a subset restricted to misconceptions unseen in the training fold, so they could watch the number that mattered.

#### Stage 1: a free misconception guess in the query

**What.** Before retrieval, an off-the-shelf Qwen2.5-32B-Instruct-AWQ read each row with a 2-shot prompt and wrote a guess at the misconception. That text was appended to the retriever query as an `<LLMOutput>` field, after the question, correct answer, wrong answer, construct and subject.

**Why it worked here.** The query and the label live in different registers: a question like "5 x 4 + 6 / 2, answer 13" and the label "Carries out operations from left to right regardless of priority order" share almost no words (the slides use this exact pair). A generated sentence written in label style bridges the gap before any embedding is computed. The writeup says only that "initial tests without fine-tuning showed improvements in both CV and public scores"; the gain is not quantified. The slides add that 32B was chosen because its explanations were clearly better than 7B's and 14B's.

**Assessment.** This is the same move as 5th's distilled explanation and 1st's reasoning text: spend an LLM call to rewrite the query into the label's language. 4th did it with zero training, which makes it the cheapest version in the top five. The unreported delta is the weak spot; 5th measured its version at +0.04 retriever CV, which suggests the idea carries real weight.

#### Stage 2: two retrievers, negatives drawn only from seen labels

**What.** Two last-token-pooled LLM embedders, trained with a cosine-times-20 cross-entropy (multiple negatives ranking) loss, LoRA r 32 and alpha 64, 10 epochs, lr 1e-4:

| Retriever | Negatives per query | Training cost | Folds shipped | MAP@25 | Recall@25 |
|---|---|---|---|---|---|
| Qwen2.5-14B-Instruct | 47 (6 pairs per batch plus 42 random) | not reported | 5 | 0.511 | 0.923 |
| Qwen2.5-32B-Instruct-GPTQ-Int4 | 255 | 10 h per fold on one A100 | 2 | 0.554 | 0.926 |

*Source: [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/takoi-charmq-kami-4th-place-solution), comment thread and [exp345.py](https://github.com/TakoiHirokazu/kaggle-Eedi-4th-solution/blob/main/exp345.py). charmq's earlier baseline exp010 used 96 negatives; exp012, the shipped one, used 256 per batch.*

At inference the two embeddings were concatenated, so one cosine search reflects both models. The 32B needed 50 minutes per fold even in vLLM, which the team had to modify to return embeddings (the patch was not released), so only 2 of its 5 folds made the submission.

The negatives were random, but **only from misconceptions that are positives in the training fold**: `negative_misconception = x_train["MisconceptionId"].unique()`. The slides give the reason. An unseen misconception used as a negative is never anyone's positive, so the loss pushes it away from every query at once, and the model learns "this label is far from everything", exactly the wrong lesson for a test set where it may be the answer.

**Why it worked here.** Read the table across. Going from 14B to 32B and from 47 to 255 negatives lifted MAP@25 by 0.043 but recall@25 by only 0.003. MAP rewards putting the right label first; recall@25 asks only that it be somewhere in the 25 the reranker will read. A reranker that reads the whole list cares about the second number, which is why a 2-fold 32B was enough and why concatenation (cheap) beat separate searches. The writeup also reports MAP about 0.7 and recall about 0.99 for the 32B on the generated questions, far above real-data numbers; one plausible reading is that synthetic questions are cleaner and easier than Eedi's real ones, which is a reason to use them for coverage rather than for model selection.

**Assessment.** The negative restriction is the idea in this stack most worth stealing for any retrieval task with an open label set. It costs one line, it has a clear mechanism, and on the reranker side the team measured it (below). On the retriever the evidence is thinner: the author says the choice rested on CV alone, publishes no figure, and never submitted a version without the restriction.

#### Stage 3: candidates with reserved unseen slots

**What.** Each row's reranker candidates were the **top 25 over all misconceptions plus the top 15 over unseen misconceptions only**, deduplicated, so 25 to 40 candidates per row. The title of the [submission notebook](https://www.kaggle.com/code/charmq/eedi-pp040-ret15-exp345-341-348-multi-32b-ret-c015) spells out the recipe: post-process 0.40, 15 unseen slots, the 14B retriever exp345, reranker merges 341 and 348, the multi-32B retriever and charmq's reranker exp015.

**Why it worked here.** If the retriever under-ranks unseen labels, the right one may sit at rank 60 for a test row and no reranker can rescue it. Reserving slots guarantees the reranker sees the best unseen candidates even when the retriever is biased.

**Assessment.** Cheap, and robust to the exact count: the cost is up to 15 extra reranker calls per row. The writeup reports no sweep over the 15, so we cannot say how sensitive the number was.

#### Stage 4: three 32B yes/no rerankers, each a LoRA average

**What.** Qwen2.5-32B-Instruct-GPTQ-Int4, QLoRA r 16, alpha 32, dropout 0.05 on all seven projection matrices, max length 1,024, 2 epochs, lr 1e-4, trained as SFT on a prompt ending in "Answer:Yes" or "Answer:No" (completion-only loss). The score at inference is the probability of the single token "Yes"; the slides say they chose a one-token output so vLLM could serve it fast on two T4s. The prompt includes the **correct answer text**, which the slides say "contributed greatly".

| Reranker | Training data | Pos : neg | Built as | Fold-1 MAP@25 | Fold-1 unseen-only MAP@25 |
|---|---|---|---|---|---|
| Model 1 | competition data | 1 : 9 | mean of fold 1 and fold 2 LoRAs | 0.653 | 0.601 |
| Model 2 | competition data | 1 : 9 | mean of fold 3 and fold 4 LoRAs | 0.653 | 0.601 |
| Model 3 | competition data plus 2,500 generated | 1 : 19 | mean of 2 fold LoRAs, 10 h per fold on 4x A100 | 0.664 | 0.605 |

*Source: [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/takoi-charmq-kami-4th-place-solution); the writeup gives one fold-1 figure for Models 1 and 2. All three are built by averaging fold LoRAs (a plain parameter mean, per the author in the comments), and the final score is the average of the three models' outputs.*

Two details are easy to miss. First, the reranker's **training** candidates did not come from the shipped retrievers but from a weaker ensemble of SFR-Embedding-2_R, bge-large-en-v1.5 and gte-large-en-v1.5 (35 candidates per row). That ensemble had lower recall@25, yet the reranker trained on its candidates scored better on the public board. Second, the same seen-only rule applied to reranker negatives. This is the one ablation the team quantified: per the author, restricting negatives to train-positive misconceptions improved a single reranker by **about 0.025 on both public and private**.

The filter is short. From [exp341.py](https://github.com/TakoiHirokazu/kaggle-Eedi-4th-solution/blob/main/exp341.py) (MIT licence), inside the fold loop:

```python
        x_train_posi = x_train[x_train["y"] == 1].reset_index(drop=True)
        x_train_neg = x_train[(x_train["y"] == 0) & (x_train["MisconceptionId"].isin(
            x_train_posi["MisconceptionId"].values))].reset_index(drop=True)
        x_train_neg = x_train_neg.sample(frac=1, random_state=seed).reset_index(
            drop=True)
        x_train_neg["num"] = np.arange(len(x_train_neg))
        x_train_neg["nega_rank"] = x_train_neg.groupby(by="id")["num"].rank()
        x_train_neg = x_train_neg[x_train_neg["nega_rank"] < config.nega_num
                                  ].reset_index(
            drop=True)
        x_train = pd.concat([x_train_posi, x_train_neg]).reset_index(drop=True)
```

1. `x_train` holds every (row, candidate) pair from the training folds; `y` is 1 for the gold misconception and 0 for the other retrieved candidates.
2. `x_train_posi` keeps the positives.
3. The negative filter keeps a candidate only if its `MisconceptionId` is the positive of *some* training row. A candidate that is never a positive, which includes every test-only misconception, is dropped, so the model is never told "No" about a label it has never seen a "Yes" for.
4. The shuffle with a fixed seed randomises which negatives survive.
5. `num` and the per-row `rank` number each row's surviving negatives 1, 2, 3 in shuffled order.
6. `nega_rank < nega_num` with `nega_num = 10` keeps 9 negatives per row, the 1 : 9 ratio of Models 1 and 2.
7. Positives and sampled negatives are concatenated into the SFT set.

![Why unseen labels must not be negatives: two embedding-space panels](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-26.webp)

The figure above pictures what line 3 prevents: with unseen labels in the negative pool, training pushes them away from every query, so at test time the true unseen label starts far from its question; with the restriction, unseen labels are simply left where pretraining put them.

**Why it worked here.** A pointwise yes/no reranker scores each candidate alone, so any prior it learns about a label ("this one is usually No") is applied to every row. Negatives drawn from never-positive labels teach exactly such a prior against the labels that dominate the test set. The +0.025 is the size of that damage on a 32B model.

#### Stage 5: synthetic questions from a 100-shot 72B prompt

**What.** Qwen2.5-72B-Instruct-AWQ in vLLM wrote one question per unseen misconception per seed, with **100 random train questions as few-shot examples** in each prompt (about 20,000 tokens, `max_model_len=20000`, temperature 0). Eight seeds produced about 8,000 questions, published in the charmq repo as `train_gen_8k.csv`. Only 2,500 of them went into Model 3, because training on all 8,000 would have taken too long, not because quality fell (author, comments).

**Why it worked here.** The slides explain the 100: with only a few examples, generated questions were often mathematically wrong; with 100, most were correct. The large context shows the model the dataset's style, difficulty and the way distractors map to misconceptions. The 72B was also expected to transfer knowledge the 14B and 32B lacked.

**What it bought.** Look at the reranker table again. Model 3's fold-1 CV beats Models 1 and 2 by 0.011 overall and only 0.004 on unseen-only rows. That small unseen gain is expected, not disappointing: the synthetic questions cover the 983 test-only labels, which never appear in a train fold, so CV cannot see their main benefit. The evidence that counts is on the board: adding Model 3 to the ensemble lifted **private by about 0.01**.

#### Stage 6: shrink seen labels by 0.40

**What.** After averaging, every seen misconception's score was multiplied by **0.40**. The team tried other coefficients and kept 0.40 because it gave the best public score; the values tried are not published.

**Why it worked here.** If most test rows have an unseen gold label, a uniform penalty on seen labels moves the unseen candidates up the list. It tilts the final ranking toward unseen labels; the sources give no further mechanism.

**Assessment.** This is the one fragile step: one scalar tuned on 28% of the test. It held, since the team went from public 3rd (0.65568) to private 4th (0.60044), a smaller slide than the teams ranked 1st and 2nd on the public board (to 3rd and 7th). 3rd place used the same kind of LB-probed boost and also held a medal, so on this test set the prior "unseen is more likely" was true enough to survive the split.

#### What they dropped

- 7B and 14B rerankers, "overwhelmingly" worse than 32B per the slides; no numbers given.
- More 32B retriever folds: 50 minutes each did not fit the nine hours.
- The SFR/bge/gte retriever ensemble at inference (lower recall), kept only as the source of reranker training candidates.
- A few-shot generator with a handful of examples (low-quality, often wrong maths).
- Fine-tuning the misconception-guess model: never needed, the untuned 32B already helped.

**Assessment.** 4th place is the clearest case in the top five of a team treating "unseen labels" as a property to engineer at every stage rather than a single trick. Compared with the winner, they chose breadth over depth: three 32B pointwise rerankers and no 70B-class model, where 1st ran a 72B listwise reranker on the top five. Compared with 6th, who reached a similar conclusion (excluding test-only misconceptions from reranker training was his largest gain), they also measured it: +0.025 from one line of pandas is one of the best payoffs per line of code reported in any writeup here. The x0.40 is the part I would not transfer without a validation set that looks like the test; everything else (seen-only negatives, reserved slots, a weaker candidate source for reranker training, many-shot generation for coverage) carries over to any classifier with a long, partly unlabelled label space.

### 5th: Ebi & ktr, one token ranks 52 candidates

**What.** The most unusual top-five stack: a weak retriever rescued by a reranker that reads 52 candidates at once and answers with a single letter. The [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/ebi-ktr-5th-place-solution) is detailed, and the training code is public in [ebinan92/Eedi-5th-solution](https://github.com/ebinan92/Eedi-5th-solution), with a [config](https://github.com/ebinan92/Eedi-5th-solution/blob/main/config/exp_gpu.yaml) the author describes as almost identical to the best submission and a [run_all.sh](https://github.com/ebinan92/Eedi-5th-solution/blob/main/run_all.sh) that gives the order: generate questions, split folds, distil explanations, train five bi-encoders, retrieve, train the listwise reranker. The single-token idea came from teammate kcotton21 at the start of the competition.

![5th place: 52 lettered candidates, one output token](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-12.webp)

The figure above shows the core trick: every candidate gets a letter, and the probability of each letter as the next token is that candidate's score.

#### Stage 1: synthetic questions with look-alike shots

**What.** gemini-1.5-pro (via OpenRouter, 100 concurrent requests) wrote **one question per misconception with no training question**, 4-shot. The shots were not random: they were the train questions whose misconception *name* was most similar, under stella_en_1.5B_v5 embeddings, to the one being generated.

**Why it worked here.** For example, a question for a misconception such as confusing area with perimeter is best modelled on questions about neighbouring misconceptions, which share topic, format and distractor style. Per the author, similar-name shots beat random shots by **+0.011 to +0.014 on local CV, public and private alike**. Gemini Flash and Pro gave no difference.

**Assessment.** Same goal as 4th's synthetic set, opposite design: 4 curated shots and a frontier API model versus 100 random shots and a local 72B. Both worked, which suggests what matters is that the shots look like the target, whether by selection or by sheer number. One honest failure: more than one question per misconception made local CV worse, so it was never submitted; the author later suspected it would have helped on the public board, a reminder that CV cannot score test-only labels.

#### Stage 2: an explanation for every row

**What.** Qwen2.5-32B-Instruct (AWQ in the repo) wrote a short explanation, at most 200 words, of why the correct answer is right and what misconception produces the wrong one. It went into both the retriever and the reranker inputs as an `IncorrectReason` field.

**What it bought.** **+0.04 retriever CV and about +0.01 reranker CV**, the largest measured single gain in this stack.

#### Stage 3: a deliberately weak, cheap retriever

**What.** stella_en_1.5B_v5 with LoRA via SentenceTransformers, CachedMultipleNegativesRankingLoss, 1 epoch, a per-device batch of 640 (the cached loss makes that fit on one RTX 4090), lr 1e-3, best checkpoint by recall@100. Negatives came from `mine_hard_negatives` with `range_min=512` and `num_negatives=2`: sampled only from rank 512 onward, so they are easy negatives. The writeup gives LoRA r 32 and alpha 64; the repo config has r 48 and alpha 96. Retriever CV 0.41, LB 0.39.

**Why it worked here.** The author's answers in the comments explain each knob: hard negatives "weren't effective with this data", gains plateaued at 2 negatives, more than 1 epoch overfit, and batches above 640 added little. The target metric was recall@100, not MAP, because the reranker reads the top 104: a weak first-place ranking does not matter if the gold is somewhere in the window.

**Assessment.** 0.41 is far below 4th's 14B retriever at 0.511, yet it sits next to a 0.597 private finish, the best evidence in this competition that retriever MAP is the wrong thing to optimise when the reranker is deep.

#### Stage 4: the 52-letter listwise reranker

**What.** Qwen2.5-32B-Instruct, plain bf16 LoRA (not QLoRA, to avoid quality loss when merging), r 24, alpha 48, lr 5e-5, cosine schedule, 1 epoch, global batch 8, max length 1,900 in training and 2,048 at inference. The prompt lists 52 candidates labelled A to Z then a to z in retriever order, states their rank range ("rank: 1-52"), and the target is the gold candidate's letter, or **"NA"** (one token in Qwen2.5's vocabulary) when the gold is not in that window. Training covered the top 208 candidates in four non-overlapping windows (1-52, 53-104, 105-156, 157-208); the loss was ordinary full-vocabulary cross-entropy, since restricting it to the 53 option tokens "showed little difference". One model took about 7 hours on a rented A100; the whole project cost about USD 350 on vast.ai.

At inference the top 104 were split into two windows, each window got one decoding step, and the letter probabilities became candidate scores. The repo has no licence, so this is a paraphrase of [inference_listwise_vllm.py](https://github.com/ebinan92/Eedi-5th-solution/blob/main/src/inference_listwise_vllm.py) rather than a copy:

```python
# paraphrase, not the original code
params = SamplingParams(temperature=0, max_tokens=1, logprobs=52)
outputs = llm.generate(window_prompts, params)        # one prompt per (row, window)

for window, out in zip(windows, outputs):
    top = out.first_token_logprobs                    # the 52 most likely next tokens
    for slot, letter in enumerate(LETTERS_A_to_z):    # A..Z, a..z
        prob = exp(top[letter]) if letter in top else 0.0
        window.score[window.candidates[slot]] = prob

for row in rows:                                      # pool both windows of a row
    scores = merge(w.score for w in row.windows)      # mean if a candidate repeats
    row.ranking = sorted(scores, key=scores.get, reverse=True)
```

1. One generated token per window, with the top 52 log-probabilities returned, is the entire reranker call; no text is decoded.
2. Each letter's probability becomes the score of the candidate printed next to that letter.
3. A letter that falls outside the returned top 52 (for instance because "NA" or another token took a slot) gets score 0.
4. The two windows' scores are pooled and sorted into one list of 104.

**Why it worked here.** In one forward pass the model attends over all 52 candidates together, so it judges which label is *more* plausible relative to its neighbours, something a pointwise yes/no scorer like 4th's cannot do. The design rests on the [single-token listwise reranking paper](https://arxiv.org/abs/2406.15657). Pooling two windows is the subtle part: each window's probabilities sum to one on their own, so they are not obviously comparable. My reading is that the "NA" target is what makes them comparable: a window that does not contain the gold learns to send its mass to "NA", so its letters come out low, and the top window's real match wins the merged sort.

**Ablation: window depth and folds.** The writeup's one table, cv (public) [private], reproduced from the [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/ebi-ktr-5th-place-solution) (the original prints the first private score as "0572"):

| Reranker models | 52 x 1 (top 52) | 52 x 2 (top 104) | 52 x 3 (top 156) |
|---|---|---|---|
| fold 4 | 0.623 (0.627) [0.572] | 0.626 (0.633) [0.581] | 0.630 (0.631) [0.581] |
| fold 3 | | (0.644) [0.581] | |
| fold 3 + 4 | | (0.650) [0.590] | |
| fold 2 (60% sample) + 3 + 4 | | (0.653) [0.597] | |

![5th place ablation: private score by window depth and by number of fold models](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-27.webp)

The chart above plots the private column: depth pays once and then stops, while extra fold models keep paying.

Three readings. **Depth saturates at 104**: the second window is worth +0.009 private, the third adds CV (+0.004) but nothing private and -0.002 public, so it was dropped. **Folds carry the late gain**: one fold model scores 0.581, two score 0.590, and adding 60% of a third reaches 0.597, +0.016 in total, more than the second window. **CV and LB agree**: 0.626 against 0.633 for the shipped single model, because of the split below. The third fold is partial because GPTQ plus vLLM ran about 120 minutes per fold model and random Kaggle submission delays ([thread](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/550743)) kept part of the third fold model's run out of the best submission.

#### Stage 5: SubjectId folds

**What.** The team started with GroupKFold(5) on QuestionId and found LB far below CV. They switched to GroupKFold(5) on **SubjectId**, which puts more misconceptions only in the validation fold, the way the test does.

**Assessment.** The same lesson 1st (ConstructId folds) and 6th (equal-weight seen/unseen) reached by other routes: pick the split that reproduces the test's share of unseen labels, and CV becomes usable. Here the gap closed to 0.007.

#### What did not work

- Other single-token alphabets: letter pairs, letter plus digit, Japanese hiragana; all worse than the 52 letters.
- QwQ-32B-Preview.
- Two-step reranking, Qwen2.5-7B over 104 then 32B over 52.
- Example problems or misconceptions added to the reranker prompt.
- A third window (top 156): CV up, LB flat.
- Hard negatives for the bi-encoder.
- More than one synthetic question per misconception (CV down, never submitted).

**Assessment.** 5th is the counterweight to everyone who spent their budget on the retriever. With a 1.5B embedder at 0.41 CV, two cheap inputs (look-alike shots, a distilled explanation) and one well-designed 32B listwise reranker, they finished 0.003 behind 4th, which ran two LLM retrievers and three rerankers. Against the winner, the difference is the final stage: 1st ran a 72B listwise pass over the top 5 after 14B and 32B pointwise passes, while 5th asked one 32B to sort 104 candidates in two token predictions. The single-token listwise trick is the most transferable idea in the stack, since it turns any instruction model into a fast comparative ranker for up to 52 items per call; its limits are the alphabet size (bigger alphabets hurt) and the calibration question across windows, which the "NA" target only partly answers. The reported total bill, about USD 350, makes it also the cheapest documented route to a top-five finish.

### 6th: Nikita Babich, a split that weighs unseen labels equally

**What.** A solo entry (Kaggle display name Nikita Babych) built around one argument: the common QuestionId split, where unseen misconceptions make up at most about 20% of a fold, rewards a model that overfits the seen ones. He finished 5th public (0.65040) and 6th private (0.58998), and he credits the hosts for balancing seen and unseen labels across the two halves of the test. The [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/nikita-babich-6th-place-solution) is detailed on mechanism and thin on numbers: three LB deltas, no CV table, no code. I searched GitHub, Hugging Face and the web and found no repository, slides or blog; the Kaggle model `andreygalichin/qwen2.5-32b-r32-a16-synth-merge-smooth-full` that sometimes surfaces next to his name belongs to the 14th-place team eeee, not to him.

![6th place: the same model scored by two validation weightings](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-13.webp)

The figure above is his validation argument. His example, in MRR: a fold that is 80% seen and 20% unseen, with a model at 0.65 on seen and 0.30 on unseen, scores ${0.65 \times 0.8 + 0.30 \times 0.2 = 0.58}$, which he says is "far away from what the LB would display". Weighting the two halves equally (my arithmetic, not his) gives 0.475, and that is the number that tells you the unseen half is broken.

#### Validation

**What.** He assumed the hidden test was roughly balanced between seen and unseen misconceptions, so his CV gave the two groups equal weight. To save rented-GPU money he validated on a single fold and reports that results "across different folds were very similar".

**Why it worked here.** The leaderboard rewarded what the hidden test contained, and the hidden test was full of labels absent from train. A QuestionId split hides that because seen labels dominate each fold. Reweighting is the cheapest fix there is: no new folds, no new training, just a different average over the same predictions.

**Assessment.** This is the same insight 1st (ConstructId folds) and 5th (SubjectId folds) reached by changing the split itself; his version changes the weighting instead. The reweighting is cheaper but depends on a guess about the test mix (balanced), while a structural split makes unseen labels appear naturally. One fold is a real risk when fold-to-fold variance is unknown; he accepted it to afford more experiments, and the result suggests the trade was fine.

#### Synthetic questions for the retriever only

**What.** Training the retrievers on train data alone "showed bad results", so he generated questions for unseen misconceptions. He compared LoRA-pretraining the generator against few-shot prompting with Qwen 32B and 72B Instruct; LoRA pretraining seemed to "decrease the models' reasoning abilities (catastrophic forgetting ?)", and few-shot won, matching the conclusion of the Eedi-team [distractor-generation paper](https://arxiv.org/abs/2404.02124). The recipe:

- Qwen2.5-72B-Instruct as the writer (32B "struggled with tricky misconcepts").
- Three random few-shot examples taken from the most similar train misconceptions.
- A full question in the train format, with only one distractor tied to the target misconception.
- Three questions per misconception, repeated for three seeds: nine per misconception.
- 2x A40 for about 3 hours to generate everything.

**Why it worked here.** The retriever has to embed misconceptions it has never seen next to a question; nine examples per label give it at least a few positives for every one of them. Few-shot output also stays close to the real dataset's style, which matters for an encoder that learns surface patterns.

**Assessment.** The weakness he names honestly: generated questions copy the phrasing of their few-shot examples, and no prompt engineering fixed that without breaking the distractor-to-misconception link. His retriever then showed an odd signature: MRR on unseen labels became much higher than on seen ones (synthetic oversampling), yet recall stayed the same for both. His reading is that synthetic data taught the easy misconceptions well and the complex ones not at all. Compared with 1st place's Claude-written questions in clusters of confusable misconceptions, this is a cheaper, open-weights generator with less diversity; it was enough for the retriever, and he kept it out of the reranker entirely (below).

#### Four retrievers

**What.** gte-Qwen2-7B-instruct, Salesforce SFR-Embedding-2_R, bge-multilingual-gemma2 and the [public Qwen2.5-14B retriever notebook](https://www.kaggle.com/code/anhvth226/eedi-11-21-14b), each trained with LoRA r=64, alpha=128, batch 32, bnb 4-bit, and five negatives per sample drawn from the 30 most similar misconceptions. Negatives were mined twice: an initial mining followed by 1,600 training steps, then re-mining with the trained model followed by 400 more. One model took about 9 hours on a single RTX 3090. LaTeX was flattened to plain text with the `pylatexenc` library because its redundant symbols slowed convergence; two of the ensemble members kept raw LaTeX in case the conversion dropped something.

**Why it worked here.** Four architectures from three families make different retrieval mistakes, and a 50-option reranker downstream needs recall more than a sharp top 1. The LaTeX cleaning is a small, honest data fix: the inputs came from OCR, and symbol noise costs a 4-bit LoRA model sample efficiency.

**Assessment.** He does not report how the four lists were fused or the per-model recall, so the value of each member cannot be separated. The configuration (r=64, two mining rounds, 2,000 steps) is mainstream; what is distinctive is the sources of diversity (four families, two input formats) rather than any single model. Compare 8th, who used four folds of one 14B model, and 7th, whose main retriever was one SFR model.

#### The 50-option reranker

**What.** Qwen2.5-32B-Instruct with LoRA r=64, alpha=128, batch 2 with 6 gradient-accumulation steps, served AWQ 4-bit; one model took about 6 hours on one A40. Each training row held 50 options: the true misconception plus 49 negatives sampled at random from the retriever's top 100, the positive at a random position, and the model classified which option was right. `DataCollatorForCompletionOnlyLM` restricted the loss to the answer tokens, which he calls "crucial".

**Why it worked here.** Random sampling and random placement stop the model from learning the shortcut "the answer is usually among the first few", which a retriever-ordered list teaches. Completion-only loss keeps the gradient on the decision instead of on reproducing the long prompt.

**The biggest single gain.** He excluded every test-only misconception (labels that appear nowhere in train, so only in synthetic data) from reranker training, and calls this "probably the biggest LB improvement after reaching 0.6 on the public", about 0.61 to 0.63. Consistent with this, synthetic rows in reranker training "did not work". The reranker learned to *judge* a misconception against a question from real data only, and that skill transferred to unseen labels.

**Assessment.** This is the sharpest disagreement in the top 10. 1st and 4th fed synthetic rows to the reranker and gained; 6th removed them and gained more than from anything else. My reading: synthetic questions written from the misconception text make the reranker's task too easy (the question echoes the label), so a reranker trained on them learns string matching. Teams with higher-quality, cluster-aware synthetic data (1st) avoided that; 6th's few-shot rows, which he says copy their examples' phrasing, did not.

#### Self-distillation across seeds

**What.** Close to the deadline: train the reranker with one seed; build a second training set with another seed (different negatives, different position of the positive); infer the first model's logits on it; retrain with KL-divergence distillation plus cross-entropy. About +0.01 public.

**Why it worked here.** His intuition, which I find convincing for this dataset: several misconceptions can be technically correct for one wrong answer, and a hard one-hot target punishes the model for ranking a valid near-duplicate highly. Soft labels let the near-duplicate keep some probability.

**Assessment.** A cheap regulariser (one more training run per model, no inference cost) whose gain is at the edge of public-LB noise. 1st place's teacher pseudo-labels and 10th's offline 72B distillation are the same family; 6th is the only one who distilled a model into a re-seeded copy of itself.

#### Rephrased misconceptions as test-time augmentation

**What.** Qwen2.5-32B-Instruct rewrote every misconception into one format holding both the missing knowledge and the student's belief, because the originals mix the two styles. At inference the reranker scored both the original and the rephrased list, and the logits were combined: about +0.01 public.

**Why it worked here.** Two phrasings of the same label give two partly independent reads from the same model; averaging them reduces the variance of any single wording. Label-side rewriting is free at test time because it happens offline.

**Assessment.** 7th tried rephrasing for the retriever and saw recall "almost same"; 6th used it on the reranker as an ensemble member and gained. Same idea, different stage: rephrasing does not add knowledge, it adds a second vote.

#### The second stage: top 2, both orders

**What.** He noticed that Qwen tends to preserve the retriever's order, which the [pairwise ranking prompting paper](https://arxiv.org/abs/2306.17563) also reports for LLM rankers. Two responses: he retrained the retrievers "with more focus on MRR", and he added a second stage that takes a small window from the top of the first-stage list, scores every permutation of it and averages the logits. To his surprise the best window was 2: score the top two, swap them, score again, average.

![6th place: scoring the top 2 in both orders cancels the first-slot bias](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-28.webp)

The figure shows the mechanism with illustrative numbers: when the model gives a bonus to whichever option comes first, a close pair keeps the retriever's order; averaging over both orders removes the bonus and lets the genuinely preferred misconception take rank 1.

**Why it worked here.** MAP@25 with one correct label is dominated by whether that label is at rank 1 or rank 2 (1.0 versus 0.5). The rank-1/rank-2 boundary is exactly where an order-biased reranker is least reliable, so de-biasing just that pair buys most of the attainable gain for two extra forward passes.

**Assessment.** No delta is reported for this stage. It is the cheapest idea in his pipeline and the most transferable: any listwise LLM reranker in production has position bias, and a 2-permutation check on the top pair costs almost nothing. 94th place reranked the top 3 over three shuffled orders for the same reason.

#### What did not work, and budget

- fp16 rerankers trained with all LoRA adapters and quantised afterwards.
- A Qwen 72B reranker: "the same results as for 32B".
- Synthetic data in reranker training.
- LoRA-pretraining the question generator.

Blackouts in Ukraine made a home machine impractical, so everything ran on rented VMs, mostly A40 with some A100, for about USD 300 in total. He does not report inference time or how many reranker models were in the final submission.

**Assessment.** 6th is the budget winner of the top 10: one person, open-weight generator, 32B ceiling, a few hundred dollars. Where 1st and 2nd bought their margin with 72B rerankers and frontier-API data, 6th spent effort on making the evaluation honest and on de-biasing the 32B he had, and lost 0.060 from public to private, less than the public top two (0.068 and 0.076). His 72B result (no gain over 32B) contradicts 1st and 2nd; it suggests his bottleneck sat elsewhere, most likely in retriever recall, though he does not test this.

### 7th: terekaerumasahmet, three pipelines and a rank vote

**What.** Public 2nd (0.66270), private 7th (0.58693), four members: kaerunantoka (kaerururu), tereka, irrohas (Masaya) and aerdem4 (Ahmet). The final submission was three Qwen2.5-32B reranker pipelines merged by summing ${1/\text{rank}}$; two of the pipelines had their own retrievers, the third reranked the others' top 9. Sources: the [team writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/terekaerumasahmet-private-7th-public-2nd-place-sol), [Masaya's part](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551430) with his full prompt, and kaerururu's 33-page [Japanese talk deck](https://docswell.com/slide/53GLVL/684M19YR/download), which gives the whole public-LB progression with run times. No member published a repository.

![7th place: three pipelines' lists merged by summed reciprocal rank](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-14.webp)

The figure above is the final merge: each pipeline's top 25 converted to reciprocal-rank scores, summed per misconception, and re-sorted.

#### Pipeline 1 (Masaya): reasoning-augmented retrieval and a 40-option reranker

**What.** The retriever query carried a Qwen2.5-32B explanation of why the student chose the wrong answer, which he says was inspired by the [zero-shot question generation paper for passage retrieval](https://arxiv.org/abs/2204.07496) (Sachan et al., 2022). The retriever was SFR-Embedding-2_R in bnb 4-bit with LoRA r=4, alpha=8, 4 negatives, query length 128, passage length 64, 15 epochs, lr 2e-5, trained after sayoulala's [recipe thread](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/543519). Null misconceptions in train were filled by GPT-4o-mini, and the 100-deep hard-negative pool dropped any misconception unseen in training data. Qwen2.5, gte-Qwen2 and bge-en-icl retrievers did "not improve (or almost the same)".

The reranker was Qwen2.5-32B-Instruct-AWQ with LoRA r=8, alpha=16, lr 1e-4, 2 epochs, trained on original data only with out-of-fold retriever candidates as options. Each option got a single-token label (1 to 9, then letters) and the model's last token was trained as a classification target. His published example ends with:

```console
You must choose the misconception from the following options:

1. Inserts brackets but not changed order of operation
2. Carries out operations from left to right regardless of priority order, unless brackets are used
...
A. May have made a calculation error using the order of operations
...
<|im_start|>assistant
Misconception: 2
```

It ran twice, on candidates 0 to 40 and 20 to 60; the merge kept the top 20 of the first window and the top 5 of the second (Ahmet's idea). Pipeline time: 210 minutes, 140 if run once.

**Why it worked here.** The generated explanation moves the query into the same language as the misconception text ("carries out operations left to right") and away from the LaTeX of the question. Removing unseen misconceptions from the negative pool stops the retriever from being trained to push down exactly the labels the test needs. Masaya's note on that change: "CV does not change, LB improved much", the clearest single-sentence evidence in the competition that QuestionId CV was blind to unseen labels.

**Assessment.** The listwise single-token format is the same family as 5th's 52 letters and 6th's 50 options. The tiny retriever LoRA (r=4) is unusual against 6th's r=64 and 8th's r=32; with an explanation-enriched query the encoder needed little adaptation.

#### Pipeline 2 (tereka and kaerururu): yes or no per candidate

**What.** Two retrievers averaged with weights: an SFR-Embedding-2_R with 100 hard negatives, trained on original plus synthetic questions from Gemma2-27B and Qwen2.5-32B ("lb 0.378" alone), and sayoulala's public model. 70 candidates, filtered with Pipeline 1's predictions to save time. The reranker was Qwen2.5-32B-AWQ with LoRA, answering "yes" or "not" per candidate, trained on original data plus synthetic questions for unseen misconceptions. Single fold throughout.

**Why it worked here.** A pointwise yes/no reranker has no position bias and scores every candidate independently, so its mistakes differ from the listwise pipelines'. That difference, not its standalone strength, is what a vote can use.

#### Pipeline 3 (Ahmet): 9 options, shuffled

**What.** No retriever in the final version. Qwen2.5-32B read each pipeline's top 9 as a 9-option question, trained with the option order shuffled and run with order TTA, so its output does not depend on input order.

**Why it worked here.** It is a narrow, order-independent judge on the shortlist where MAP@25 is decided, the same argument as 6th's top-2 permutation stage, applied to nine options instead of two.

#### The rank vote and the unseen boost

**What.** Each pipeline's ranked list became scores ${1/1, 1/2, \ldots, 1/25}$; scores were summed per (pair, misconception) and sorted by the sum, with ties broken by Pipeline 1's then Pipeline 2's score. The writeup prints the code as a Polars snippet; it carries no licence, so this is a paraphrase:

```python
# paraphrase of the team's Polars snippet (forum post, no licence)
def rank_vote(pipeline_lists, depth=25):
    scores = {}
    for ranked in pipeline_lists:            # one list per pipeline
        for i, mid in enumerate(ranked[:depth], start=1):
            scores[mid] = scores.get(mid, 0.0) + 1.0 / i
    return sorted(scores, key=scores.get, reverse=True)[:depth]
```

1. Every pipeline contributes only ranks, never raw scores, so a yes/no probability and a 40-way softmax can be combined without calibration.
2. ${1/i}$ makes rank 1 worth twice rank 2 and 25 times rank 25, so agreement near the top dominates.
3. A misconception two pipelines both put at rank 2 (score 1.0) ties one that a single pipeline puts at rank 1; the team's tie-breaks then fall back to the pipelines in a fixed order.

After the vote, Ahmet's post-processing boosted unseen misconceptions. In his words in the comments: "They boost them iteratively even more unless they become first for a question answer pair. Assumption is that they are here for a reason, they match at least one test set example." The deck describes it as multiplying unseen predictions by a constant.

#### The public-LB ladder

The deck gives every step:

| Step | Public LB | Note |
|---|---|---|
| Gemma2 reranker, 2B then 9B, on a fixed public retriever | 0.30 to 0.416 | yes/no training, retriever candidates as negatives |
| Best Gemma2-era pipeline | 0.492 | 491 minutes |
| Qwen2.5-32B reranker, small data (tereka) | 0.501 to 0.522 | beat the Gemma2 9B best |
| Qwen2.5-32B trained on full data | 0.522 to 0.607 | into the gold zone |
| More rerank candidates after enabling prefix caching | 0.607 to 0.620 | 260 to 401 minutes |
| Rank vote of the three pipelines | 0.625 to 0.635 | ranks instead of raw predictions |
| Unseen-misconception boost | 0.655 to 0.662 | constant multiplier |
| Qwen2.5-72B on the top N | no public gain | "private was good, public did not rise"; dropped |

Source: [kaerururu's deck](https://docswell.com/slide/53GLVL/684M19YR/download), numbers verbatim, notes translated.

![7th place: the public leaderboard ladder from Gemma2 9B to the unseen boost](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-29.webp)

The staircase makes the proportions visible: one step, the 32B reranker trained on full data, is worth +0.085, more than every later trick combined.

**Interpretation.** Model choice and data volume carried the pipeline: 0.416 to 0.607 is Gemma2 9B to a fully trained Qwen2.5-32B. Engineering (prefix caching, more candidates) was worth +0.013 and cost 140 more minutes. From 0.620 to the final 0.662 is +0.042: the deck credits the vote with 0.625 to 0.635 and the boost with 0.655 to 0.662, and does not itemise the steps from 0.620 to 0.625 and from 0.635 to 0.655. The surprise in hindsight is the 72B row: it helped private but not public, so the team dropped it, the same 28%-of-test trap that 2nd place's CQYR avoided by trusting their 72B.

#### Speed, failures and the shake-up

Speed tricks from the writeup: retriever inference split across both T4s in parallel, misconception vectors pre-computed, dynamic padding, rerankers in vLLM with AWQ 4-bit and prefix caching, and candidates pruned by an earlier pipeline's scores. The deck says this saved time was what let all four members' pipelines fit in the nine hours. Hardware was a home machine with two Titan RTX (48 GB) and a self-paid Lambda Cloud H100 80 GB.

What did not work: concatenating retriever vectors, averaging many retriever vectors, a "full-data trained" reranker (ambiguous: the deck shows full-data training lifting the 32B from 0.522 to 0.607, so this probably means training the final model on all folds without a holdout), and QwQ as a reranker.

The team fell from public 2nd to private 7th, a drop of 0.076. The boost was tuned on public feedback (28% of the test), which makes it a natural suspect, but no source attributes the drop to it, and the deck notes that the private test reportedly held many unseen-label pairs, which should favour a boost. Treat "the boost caused the fall" as a hypothesis, not a finding.

**Assessment.** 7th is a team-merge solution: three members' pipelines that already worked, combined by the simplest calibration-free vote. The vote is robust and transferable (reciprocal-rank fusion is a production standard), and the three output formats (40-way list, yes/no, shuffled 9-way) are a well-chosen source of diversity. Against 1st, what is missing is a reranker larger than 32B in the final blend and a validation split that measures unseen labels; against 6th, it is a smaller public-to-private gap that comes from trusting CV over the public board.

### 8th: Yannan Chen, two model sizes and a weight merge

**What.** A solo entry, public 13th (0.61350) and private 8th (0.58160), using only 14B and 32B models in about 6 of the 9 hours. Four Qwen2.5-14B fold retrievers produced 40 candidates; one Qwen2.5-32B read the "Yes" probability for each and kept the top 25. Sources: the [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/yannan-chen-8th-place-solution), a public [training repository](https://github.com/yannan90/kaggle-2024-Eedi-8th-place-training-code) (no licence file) and the public [inference notebook](https://www.kaggle.com/code/yannan90/eedi-recall-rerank-lb-0-601-pb-0-584), whose title reports public 0.601 and private 0.584. He credits sayoulala's recipe thread and [cdeotte's LMSYS post](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/521294) for quantisation, wise-FT and vLLM.

![8th place: the public-board ladder, step by step](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-15.webp)

The figure above is his public ladder; the table below reproduces it.

#### Synthetic rows for missing misconceptions

**What.** 983 ChatGPT-written questions, one per misconception missing from train (983 is also the missing count in 7th place's deck). Folds were 5-way by QuestionId, and for each fold extra rows were regenerated to cover the validation fold's unique misconceptions. The prompt, described in the comments: the task and field format, three or four random train examples, the target misconception(s), and a reminder not to miss any, written in his native language.

**Why it worked here.** This was his largest step: a single retriever went from about 0.3 to 0.49 public. Every misconception gets at least one positive, so none is invisible to the contrastive loss.

**Assessment.** One row per label is the thinnest synthetic set in the top 10 (6th wrote nine, 1st wrote 10.6k in confusable clusters) and the gain is still the biggest on his ladder, which says most of the value is in covering each label once; depth and diversity buy the rest.

#### Four fold retrievers with a manual curriculum

**What.** Qwen2.5-14B in bnb 4-bit with a feature-extraction LoRA (r=32, alpha=64 on q, k, v, o, gate, up and down), last-token pooling, normalised embeddings, temperature 0.02, InfoNCE with in-batch negatives gathered across GPUs. Each example paired one positive with three negatives sampled at random from a top-N hard-negative pool. Effective batch 64, 7 epochs, cosine schedule, 2x A100 80 GB. The first 4 to 5 epochs ran without synthetic data, the last 2 to 3 with it. When validation MAP@25 or recall@25 stalled he intervened by hand: learning rate stepped from 5e-4 toward 1e-5, and the negative pool shrank from 80 to 4 (with three negatives drawn from a pool of 4, that is the three hardest). He calls iterative hard-negative mining "very helpful".

At inference, folds 0, 1, 3 and 4 ran with LoRA unmerged, one model per T4, two passes. The notebook sums each retriever's weighted similarity per candidate:

| Fold adapter | CV tag (MAP@25, recall@25, x1000) | Public LB alone | Ensemble weight |
|---|---|---|---|
| fold_0 | 563, 929 | 0.481 | 0.6 |
| fold_1 | 557, 922 | 0.494 | 1.0 |
| fold_3 | 578, 926 | 0.458 | 0.2 |
| fold_4 | 572, 934 | 0.457 | 0.2 |

Source: code comments in the [inference notebook](https://www.kaggle.com/code/yannan90/eedi-recall-rerank-lb-0-601-pb-0-584).

**Interpretation.** The weights follow public LB, not CV: fold_3 has the best CV MAP (0.578) and the second-lowest weight. Fold differences of 0.037 on public are within what different validation folds can produce, so the weighting is partly fitted to 28% of the test. The ensemble itself was worth +0.02 (0.49 to 0.51).

**Assessment.** The curriculum (shrinking the negative pool from 80 to 4 as the model improves) is a hand-run version of what 14th automated with per-epoch mining refresh, and the opposite of 1st and 15th, who found iterative mining useless or picked random negatives on purpose. The difference is the starting point: a 14B retriever with only real data is weak early and benefits from easier negatives first.

#### The yes-logit reranker

**What.** Qwen2.5-32B in bnb 4-bit with a causal-LM LoRA (r=32, alpha=64, including lm_head), effective batch 64 (4 x 8 x 2 GPUs), 4 epochs, lr 5e-4, WarmupDecayLR, trained on full data with no validation. Negatives came from the four-retriever ensemble (40 per question). For each (question, misconception) pair the loss took the "Yes" token's logit, then a cross-entropy over a group of four (one positive, three negatives) with label smoothing 0.1. The prompt: "Given a math question about {ConstructName}({SubjectName}), determine whether the misconception causes the incorrect answer ... Please respond with only 'Yes' or 'No'." with system message "You are a Mathematics teacher."

Inference in vLLM (tensor parallel 2, max_model_len 1024, prefix caching, one output token, 5 logprobs). The scoring loop from the notebook, copied with its Chinese comments removed (public Kaggle notebooks are released under Apache 2.0):

```python
results = []
errors = 0
for i,response in enumerate(responses):
    try:
        x = response.outputs[0].logprobs[0]
        logprobs = []
        for k in KEEP:
            if k in x:
                logprobs.append( math.exp(x[k].logprob) )
            else:
                logprobs.append(0)
                print(f"bad logits {i}")
        logprobs = np.array(logprobs)
        logprobs /= logprobs.sum()
        results.append( logprobs[0] )
    except:
        results.append(1/2.)
        errors += 1
```

1. `responses` holds one vLLM generation per (question, candidate) pair, 40 per question; `KEEP` is the token ids of "Yes" and "No". Before this loop a logits processor added 100 to both, so they are always in the top 5 logprobs.
2. `x` is the logprob dictionary of the single generated token.
3. For "Yes" and "No", the code exponentiates the logprob back to a probability, or writes 0 if the token is missing.
4. Dividing by the sum gives ${P(\text{Yes}) / (P(\text{Yes}) + P(\text{No}))}$, a two-way probability that ignores every other token.
5. `logprobs[0]` (the "Yes" share) becomes the candidate's score; the 40 scores are then sorted and the top 25 submitted.
6. Any failure scores 0.5, a neutral value that leaves the candidate mid-list rather than crashing a nine-hour run.

#### Wise-FT on the LoRA, then AWQ

**What.** Before quantising, he merged the reranker's LoRA with wise-FT at alpha 0.8, then quantised with AutoAWQ (128 random train samples for calibration, 4-bit, group size 128, GEMM kernels). In the training repo's notebook the merge loads the LoRA state dict, multiplies every `lora_A` and `lora_B` tensor by ${\sqrt{0.8}}$ and calls `merge_and_unload`. The repo has no licence, so this is a paraphrase:

```python
# paraphrase of the wise-FT cell in Eedi_run.ipynb (repo has no licence)
alpha = 0.8
state = torch.load(lora_path)
for key in state:
    if "lora_A" in key or "lora_B" in key:
        state[key] = state[key] * math.sqrt(alpha)
model.load_state_dict(state, strict=False)
model = model.merge_and_unload()     # W = W0 + alpha * (B @ A)
```

Scaling both A and B by ${\sqrt{\alpha}}$ scales their product by alpha, so the merged weight is ${W_0 + 0.8\,\Delta W}$, exactly wise-FT's interpolation ${(1-\alpha)W_0 + \alpha(W_0 + \Delta W)}$.

![8th place: wise-FT keeps 80% of the LoRA update and adds 0.02 public](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-30.webp)

The figure puts the merge on a slider between the base model and the full fine-tune, next to the ladder step it produced.

**Why it worked here.** My reading, not his: the fine-tuned reranker overfits the seen misconceptions, while the base model still holds general knowledge about unseen ones; pulling the weights 20% back toward the base trades a little seen-label sharpness for unseen-label generality, which is what the test rewarded.

**Assessment.** +0.02 public for zero training and zero inference cost is the best return on his ladder, and the trick transfers anywhere a LoRA is merged. It is fragile in one way: alpha 0.8 was chosen on the public board, and no CV comparison of other alphas is reported.

#### The ladder, the version question and a quantisation bug

His "Key improvements (Public LB)", verbatim:

| Change | Public LB |
|---|---|
| Add synthetic data: single retriever | 0.3~ to 0.49 |
| Ensemble retrievers | 0.49 to 0.51 |
| Add reranker | 0.51 to 0.57 |
| Apply wise-FT on reranker's LoRA merging | 0.57 to 0.59 |

Source: [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/yannan-chen-8th-place-solution).

**Interpretation.** Data (+0.19) and the reranker (+0.06) carry the solution; ensembling and wise-FT add +0.02 each. The ladder ends at 0.59 but his final public score was 0.61350 and the notebook title says 0.601, so later, undocumented steps added about 0.02; the sources do not say what they were.

The gotcha he documented: he started with Qwen2.5-0.5B, and its AWQ export "kept producing random letters" because AutoAWQ did not save the lm_head and embedding weights. The fix, from the comments: load both safetensors files as dictionaries, copy each missing key from the unquantised file into the quantised one, save. Always diff the key sets after quantising a small model with tied embeddings.

**Assessment.** 8th is the most reproducible top-10 solution: public training code, a public inference notebook and a ladder that adds up. Its ceiling is the single 32B pointwise reranker reading 40 candidates with no listwise comparison and no unseen-label handling beyond one synthetic row per label; 5th and 6th compared 50 or more options in one pass, and 1st stacked three rerankers. Its rise from public 13th to private 8th, with one of the smallest public-to-private drops in the top 10 (0.032), suggests a solution that fit the public board less than its neighbours did.

### 9th: Study Hard, the retriever as a data filter

**What.** A five-person team (zuoyouzuo wrote the [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/study-hard-private-9th-public-7th-place-solution); it was his first Kaggle competition) built four pieces: GPT-4o synthetic questions filtered by their own retriever, a 50-token rationale for every wrong answer written by Qwen2.5-32B, a Qwen2.5-14B retriever on sayoulala's recipe, and a Qwen2.5-32B reranker that scores each candidate by the language model's own "Yes" token. They finished public 7th (0.64171) and private 9th (0.57114). Team member hinsay published the [inference notebook](https://www.kaggle.com/code/hinsay/kfold-recall-and-reranker), which fills in details the writeup leaves out.

![9th place: binary head versus the LM's own yes token](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-16.webp)

The picture above shows the two rerankers the team tried: a classifier with a fresh one-number head, and the causal LM that reads "Yes" off the vocabulary it already has. One caution before reading anything into it: the writeup says the binary reranker was a **14B** and the yes-token reranker a **32B**, so the comparison changes model size and head type at once.

#### The ablation table

The writeup's only table, with private scores the author added on request in the comments:

| Stage | Public LB | Private LB | Gain over previous row (public / private) |
| --- | --- | --- | --- |
| Retriever only (Qwen2.5-14B, synthetic data, rationale) | 0.547 | 0.491 | |
| + binary classification reranker (14B) | 0.606 | 0.542 | +0.059 / +0.051 |
| + causal LM "Yes" reranker (32B), instead of the binary one | 0.641 | 0.571 | +0.035 / +0.029 over binary |

Source: [writeup and comment thread](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551420). One more point sits in the comments: a Qwen2.5-14B retriever trained on a single fold **without synthetic data** scored 0.447 on the public board.

![Study Hard leaderboard progression, public and private](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-31.webp)

The chart plots each stage on both boards: the order never changes, and the public-to-private drop widens slightly as stages are added (0.056, 0.064, 0.070).

How to read it:

1. **The reranker carries all of the gain in this table.** Going from retriever to final reranker is worth 0.094 public and 0.080 private. That is two reported steps, and the first, adding any reranker at all, is the larger (0.059 public, 0.051 private).
2. **The retriever work is worth about 0.10 public, but it is confounded.** From 0.447 to 0.547 the team changed several things at once: synthetic data, the rationale in the query, more folds and a merged LoRA ensemble. The writeup never separates them, so no single one of them can be credited.
3. **The 32B-versus-14B question is open.** The 0.029 private gap between the two rerankers is the combined effect of 2.3 times more parameters and a pretrained output head. My guess is that size is most of it, given that the 32B was also the field's standard choice, but the team never ran a 14B yes-token reranker or a 32B binary one.
4. **The public-private gap is real and grows a little per stage.** Every stage loses 0.056 to 0.070 moving to private. The final 0.0706 drop is about twice sayoulala's 0.032 (below), which is one reason a public 7th became a private 9th.

#### Synthetic data and the retriever filter

**What.** GPT-4o was given a misconception and asked for a whole row: SubjectName, ConstructName, QuestionText, correct answer and incorrect answer. The number of rows is not reported. For misconceptions that appear in `train.csv`, each generated row was run through a retriever, and the row was dropped if its own target misconception was not in that retriever's top 5 or 10 (the author's comment says "top 5 or 10" without saying which). Rows for misconceptions **not** in train were kept unfiltered.

Which retriever did the filtering is stated two ways. The writeup body says the "base model", defined in a comment as a Qwen2.5-14B trained on one fold without synthetic data (0.447 public). A later comment says "the retriever with the highest score on LB". Both may be true at different times; the writeup does not say.

**Why it worked here.** GPT-4o writes plausible but often mislabelled questions: the generated wrong answer may illustrate a neighbouring misconception, not the one requested. A retriever that already knows the label space can catch rows where the text points somewhere else. Applying the filter only to seen labels is the honest part: for unseen labels the retriever has never been trained toward them, so a low rank says more about the retriever than about the row.

**Assessment.** This is the cheapest data-cleaning trick among the top 10: no second LLM call, just one retrieval pass over the generated rows. The weakness is circularity. A retriever-filtered set teaches the retriever more of what it already finds easy, and the hard rows (the ones that would teach it something) are exactly the ones it drops. 1st place took the opposite route: Claude generated questions for clusters of confusable misconceptions, so the hard cases were the point. 4th place left its 8,000 Qwen-72B rows for unseen labels unfiltered and controlled quality through a 100-example prompt instead. Study Hard's filter is a reasonable default for a team without a frontier-model budget for verification, but its effect was never measured on its own.

#### The 50-token rationale

**What.** Qwen2.5-32B-Instruct-AWQ, served by vLLM across both T4s, reads the construct, subject, question, correct answer and wrong answer and writes a short explanation of the wrong answer. The prompt asks for "a sentence, within 50 tokens", says not to compare with the correct answer, and not to prefix "Incorrect Answer:". In the notebook the call runs at temperature 0 with `max_tokens=256`, and the output is appended to the query as `### Rationale: ...`. Both the retriever and the reranker see it.

The notebook also shows where it runs: **inside the submission**, on the test rows, so the 32B rationale pass spends part of the nine-hour budget before retrieval starts.

**Why it worked here.** The query side of Eedi is a math question and an answer, while the label side is a sentence in plain English ("Carries out operations from left to right regardless of priority order"). A rationale written in that same register moves the query toward the label's vocabulary, so a cosine retriever has less of a gap to cross. The prompt's ban on comparing with the correct answer keeps the text about the student's reasoning, which is what misconception names describe.

**Assessment.** The gain is not isolated in any reported number; it is folded into the 0.447 to 0.547 step. The idea is the same family as 2nd place's offline misconception explanations (on the label side) and 1st place's distilled reasoning (+0.019, on the reranker side). Putting it on the query side at test time costs a full 32B generation pass per row, which a CPU or single-GPU deployment could not afford. 13th place found step-by-step *solutions* hurt; the difference is that Study Hard asked for the error, not the solution, and kept it short.

#### Retriever

**What.** Qwen2.5-14B-Instruct trained by contrastive learning following [sayoulala's recipe](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/543519), with the training code adapted from his [KDD Cup 2024 repo](https://github.com/BlackPearl-Lab/KddCup-2024-OAG-Challenge-1st-Solutions/blob/main/AQA/train/simcse_deepspeed_mistrial_qlora_argu.py). SFR-Embedding mined the hard negatives. Train questions whose misconception occurs fewer than 3 times were duplicated once. In the notebook the retriever runs in fp16, last-token pooling, max length 512, cosine top 25. The adapter directory names encode `64_128_epoch5_tmp002_lr1e4`, which I read as LoRA r 64, alpha 128, 5 epochs, temperature 0.02, learning rate 1e-4 (inferred from the names; matches the KDD defaults, not stated in the writeup).

The final adapter is called `hp_all_lora_ensemble`: five per-fold runs (`fold1.py` to `fold5.py`) are still in the notebook but commented out, as is a mean-of-cosines fusion and a reciprocal-rank fusion. The live path loads one merged adapter. How the fold adapters were merged is not stated.

**Assessment.** Standard for the field: 14 of 15 top-20 writeups used a decoder LLM retriever, and this one is the recipe nearly unchanged. The upsampling of rare misconceptions is a small, sensible touch for a label distribution where many labels have one or two examples. Shipping one merged adapter instead of five fold passes saves four 14B embedding passes of the whole test set, time the team then spent on the rationale and the 32B reranker.

#### The yes-logit reranker, in code

**What.** The final reranker is Qwen2.5-32B-Instruct trained with LoRA, then AWQ-quantised and served in vLLM with tensor parallelism 2 and `max_model_len` 5120. Training reused [FlagEmbedding's reranker code](https://github.com/FlagOpen/FlagEmbedding/blob/master/FlagEmbedding/abc/finetune/reranker/AbsModeling.py) (MIT), which trains with cross-entropy over a group of one positive and several negatives; the team "modified code and llm prompt". Group size, learning rate and epochs are not reported. The prompt asks whether "the explanation accurately summarizes the error in the answer" and expects "Yes" or "No"; the candidate misconception is the "explanation".

At inference only the retriever's **top 20** are scored; positions 21 to 25 are appended in retriever order. The scoring code, from cell 39 of the [inference notebook](https://www.kaggle.com/code/hinsay/kfold-recall-and-reranker) (Kaggle public notebooks are released under Apache 2.0):

```python
    choices = ["Yes"]

    KEEP = []
    for x in choices:
        c = tokenizer.encode(x,add_special_tokens=False)[0]
        KEEP.append(c)

    class DigitLogitsProcessor(LogitsProcessor):
        def __init__(self, tokenizer):
            self.allowed_ids = KEEP

        def __call__(self, input_ids: List[int], scores: torch.Tensor) -> torch.Tensor:
            scores[self.allowed_ids] += 1
            return scores

    start = time()

    logits_processors = [DigitLogitsProcessor(tokenizer)]
    responses = llm.generate(
        sentences,
        vllm.SamplingParams(
            n=1,  # Number of output sequences to return for each prompt.
            top_p=0.9,  # Float that controls the cumulative probability of the top tokens to consider.
            temperature=0,  # randomness of the sampling
            seed=777, # Seed for reprodicibility
            skip_special_tokens=True,  # Whether to skip special tokens in the output.
            max_tokens=1,  # Maximum number of tokens to generate per output sequence.
            logits_processors=logits_processors,
            logprobs = 5
        ),
        use_tqdm = True
    )
```

Line by line:

1. `choices = ["Yes"]` and the loop look up the single token id of "Yes" in the Qwen tokenizer. Only one token matters; "No" is never read.
2. `DigitLogitsProcessor` (the name is left over from a digit-choice notebook) adds a constant 1 to the "Yes" logit at every step. A constant shift keeps the order between candidates the same; my reading is that it exists to keep "Yes" inside the top 5 log-probabilities that vLLM returns, because the code that follows reads `x[k].logprob` for the "Yes" id and writes -100 when it is missing.
3. `sentences` holds one prompt per (row, candidate) pair: instruction, then the query with its rationale, then `### Explanlation:` (sic) and the misconception name. Each of the top 20 is a separate prompt, so this is **pointwise** scoring.
4. `max_tokens=1` makes vLLM run a single forward pass per prompt; nothing is generated beyond the first token, so the cost is one prefill.
5. `temperature=0` and the seed make it deterministic; `top_p` has no effect on the returned log-probabilities.
6. `logprobs = 5` returns the five most likely first tokens and their log-probabilities; the "Yes" log-probability becomes the score, and the 20 candidates are sorted by it.

**Why it worked here.** A misconception name is a short English sentence, and "does this sentence describe the error" is a question an instruction-tuned model already understands. Reading the probability of "Yes" asks the model to use its pretrained output layer, so LoRA only has to adjust it. A classification head starts from random weights and must learn the whole mapping from the small Eedi set. That is the mechanism; how much of the measured 0.029 it explains is unknown because the model size changed too.

**Assessment.** The yes-logit pointwise reranker was the most common reranker shape in the field: 8th place read the same "Yes" logit over its top 40, and 26th used a yes/no 32B. Its weakness is that each candidate is judged alone, so it cannot compare two close misconceptions directly. The listwise rerankers higher up (1st's 72B over the top 5, 2nd's sliding window, 5th's 52-letter single token) see the candidates together, and that is the axis on which 1st to 5th beat 6th to 20th. Study Hard's reranker also had one week of training ("we started training Reranker only a week before the competition cut-off"), and still added 0.080 private over the retriever. Re-scoring only the top 20 caps its reach: a correct label sitting at 21 to 25 can never move up.

#### What they dropped

The 14B binary reranker worked (0.606 / 0.542) and was dropped "because of unefficiency"; the notebook keeps it, commented out, as `AutoModelForSequenceClassification` with one label and a merged adapter `rank-all-lora-ensemble-v2`. No other failed experiments are reported. Training hardware and GPU hours are not reported; inference ran on Kaggle's two T4s.

**Assessment.** A strong first competition built almost entirely from public parts: sayoulala's retriever recipe, FlagEmbedding's reranker loss, Chris Deotte's [vLLM 34B inference template](https://www.kaggle.com/code/cdeotte/infer-34b-with-vllm). What it adds is two cheap ideas, the retriever filter and the short wrong-answer rationale, plus the clean evidence that a 32B yes-token reranker beats a 14B classifier on this task. What it lacks against the top 5 is visible in the matrix: no reported validation scheme and no explicit unseen-label handling beyond keeping unfiltered synthetic rows, a pointwise reranker instead of a listwise one, and no model above 32B. The 0.070 public-to-private drop, the largest in the team's own table, is consistent with a public board that rewarded its seen-label strengths more than the private one did.

### 10th: sayoulala, the recipe author's own run

**What.** sayoulala (solo, 125 submissions) wrote the thread the field started from, ["Some tricks for training LLM Recall Model: CV 0.490, LB 0.352"](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/543519) (171 votes), with a [public notebook](https://www.kaggle.com/code/sayoulala/use-llm-embedding-recall-infer) (420 votes). He finished 10th private from 19th public, his second solo gold, which made him a Kaggle Grandmaster. His [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/sayoulala-10st-place-solution-summary) is short and reports no ablation numbers; most of the depth here comes from the recipe thread and his KDD Cup code.

![10th place: three merged retrievers feed a 25-option multiple-choice reranker](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-32.webp)

The figure shows the final shape: three retrievers each merged from five fold adapters, their candidates cut to a top 25, and a 32B model that answers a 25-option multiple-choice question in one token, with the probability over the option letters as the new order.

#### The recipe thread, and what it measured

The thread, posted on 31 October 2024 about a week after he joined, shared a retrieval-only model with no synthetic data. The public notebook loads SFR-Embedding-2_R (a Mistral-7B embedder) in 4-bit nf4 with LoRA r 64, alpha 128, dropout 0.05, uses last-token pooling and cosine top 25, and runs in "less than half an hour". The thread's table, rows being different backbone models:

| CV MAP@25 | CV Recall@25 | Public LB |
| --- | --- | --- |
| 0.490 | 0.882 | 0.353 |
| 0.538 | 0.910 | 0.456 |
| 0.540 | 0.922 | 0.466 |
| 0.551 | 0.928 | 0.478 |

Source: [recipe thread](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/543519). The title says LB 0.352 and the table 0.353 for the same row.

How to read it:

1. **Recall@25 moved 0.046 and LB moved 0.125.** A better backbone pulls the correct label inside the 25 more often, and once it is inside, it also tends to sit higher. That is why the rest of the field could build on this before adding any reranker.
2. **The CV-to-LB gap shrank from 0.137 to 0.073.** His CV split was by QuestionId (his reply in the thread), which lets most misconceptions appear on both sides, while the board holds many unseen labels. My reading is that the stronger backbones generalise better to those, so the gap closes; the thread does not test it.
3. **It was fragile to reproduce.** In the same thread andy2709 reported a Qwen2.5-14B with synthetic data at CV 0.5404, LB 0.511 and "iterative hard mining didn't bring meaningful gains"; in the 10th-place thread farsail reported SFR at CV 0.35, LB 0.30 and Qwen2.5-14B at LB 0.35 to 0.39. For Qwen2.5-14B that is 0.35 to 0.511 on the same board, a 0.16 spread between people, part of it andy2709's synthetic data.

He named three keys: hard-negative mining, a larger batch size, and LLM-specific training parameters. The published numbers are batch size 64 and 100 hard negatives, trained on 8x A100. Iterative mining retrains from scratch on round-one negatives instead of loading round-one weights (his answer to a question in the thread). He also said the choice between a dedicated embedding model and plain Qwen "doesn't have any impact. The training method is the same."

#### The loss, as implemented

The training code is his [KDD Cup 2024 AQA 1st-place repo](https://github.com/BlackPearl-Lab/KddCup-2024-OAG-Challenge-1st-Solutions/tree/main/AQA), which the 10th-place writeup says he reused with "some Model classes" changed. The repo has no licence, so this is a paraphrase of `forward` in [`simcse_deepspeed_mistrial_qlora_argu.py`](https://github.com/BlackPearl-Lab/KddCup-2024-OAG-Challenge-1st-Solutions/blob/main/AQA/train/simcse_deepspeed_mistrial_qlora_argu.py) as pseudocode, not a copy:

```python
# paraphrase of the repo's forward(); not the original code
def forward(queries, passages, temperature=0.02):
    q = encode(queries)            # B query vectors, last-token pooling
    p = encode(passages)           # B * G passage vectors: 1 positive + (G-1) hard negatives per query
    if training and cross_device:
        q = all_gather(q)          # pool queries from every GPU
        p = all_gather(p)          # and every GPU's passages
    G = len(p) // len(q)
    scores = cosine(q, p) / temperature      # shape B x (B * G)
    target = arange(len(q)) * G              # query i's positive sits at column i * G
    return cross_entropy(scores, target)
```

1. Each query arrives with a group of G passages, the first being its positive and the rest mined hard negatives.
2. The all-gather step makes every passage on every GPU a negative for every query, so with 64 queries per batch and the KDD group size of 4, each query competes against 256 passages, not 4. This is the "larger batch size" key from the thread: more in-batch negatives per step.
3. Dividing cosine by a temperature of 0.02 multiplies the scores by 50, so the softmax becomes very sharp and the loss concentrates on the few negatives that score close to the positive.
4. The target index `i * G` says "the right answer for query i is its own first passage"; cross-entropy over the whole row then pushes that one up and everything else down.
5. What it does not do is mask false negatives. In Eedi, two train rows can share a misconception, so a row's positive can appear as another row's in-batch negative. 1st and 14th masked those; this loss, as published for KDD, does not, and the writeup does not say whether his Eedi version added it.

The KDD run script uses lr 1e-4 cosine with 100 warmup steps, weight decay 0.01, 20 epochs, group size 4 and all attention and MLP projections under LoRA; those are the KDD settings, and his Eedi values are not published.

#### The final solution

**Retrievers.** Qwen2.5-14B-Instruct and Qwen2.5-Coder-14B-Instruct, trained in two stages: LoRA on **7k GPT-4o rows** first, then that LoRA loaded and fine-tuned on train. Each was trained on 5 folds and the fold LoRAs were merged. He integrated **three** recall models: in his words, "the 14b 5-folds, 14b-coder 5-folds, and the full 14b 5-folds". The third is not explained further; how the three lists were combined is not stated either.

**Reranker.** Qwen2.5-32B-AWQ (the writeup says "Qwen32b AWQ") trained with LoRA, posed as multiple choice: the question and answers plus the top 25 candidates, each tied to a single character; the output is the probability over those 25 characters, and training applies cross-entropy over only those 25. The leaderboard score came from "only the 5-folds (7k additional data + training data) of LoRA fusion". Which 25 characters he used is not stated.

**"LoRA fusion".** The writeup never defines it, and a commenter's question (merge into the base model, or fuse several adapters?) went unanswered. Plausible readings are weight-averaging the five fold adapters or concatenating them with per-adapter weights; I cannot tell which from what was published. An earlier version of this post said the adapters were "averaged"; that was an assumption, not his statement.

**Why it worked here.** Pre-training on 7k synthetic rows before train is a curriculum: the synthetic rows cover misconceptions train never shows, and the second stage then fits the real distribution without forgetting them all. The 25-way multiple choice is a listwise reranker in one token, the same family as 5th place's 52 lettered options: the model sees all candidates in one prompt and can compare near-duplicates, which the pointwise yes-logit of 8th and 9th cannot. If fusion means a weight merge, the five folds cost the runtime of one model per backbone; three backbones are still three embedding passes. Whether the merge also delivers an ensemble's variance reduction was not measured.

**What he tried that failed.** Distilling Qwen-72B into the reranker: "I didn't see any improvement offline, I didn't submit it. I might have been wrong, after all, the offline validation data is relatively limited." 1st place made the same kind of 72B-to-smaller transfer work with pseudo-labels from a teacher, so the failure may be his small validation set, as he suspects.

**Budget.** The writeup gives no inference time, GPU hours or training hardware for the final run; the only hardware figure is the 8x A100 from the recipe thread.

**What it bought.** Public 0.59813 (19th) to private 0.56616 (10th), a 0.032 drop, less than half of Study Hard's 0.071, one reason he passed nine teams on the private board. "LoRA fusion remains effective in any scenario," he wrote.

**Assessment.** The person whose recipe most of the board used placed below nine teams that built on it. That is the competition's headline lesson in one team: the retriever recipe was table stakes, and the gains above 0.57 came from unseen-label handling and stronger listwise reranking on top of it. His own choices hold up well against the top 10. The 25-option multiple-choice reranker is listwise like 1st, 2nd and 5th, and the small public-private drop is consistent with synthetic pre-training that covered unseen labels well, though nothing he published isolates it. What he did not have is any explicit unseen-label mechanism (4th's reserved slots, 3rd's boost, 1st's ConstructId folds) and a model above 32B. The parts that transfer to real retrieval work are the recipe itself, the two-stage synthetic-then-real LoRA schedule, and fold-adapter merging as a cheap ensemble.

## Ranks 11 to 20

**Ranks 11 to 15, by approach.** **11th, H&Y&L** ([code](https://github.com/MilchstraB/Eedi)) used no generated questions: a three-stage curriculum (an external set, then MalAlgoQA with wrong-answer rationales as misconceptions, then train) for a Qwen2.5-32B retriever and reranker; staging beat mixing, external data was worth 0.02 to 0.03 at retrieval. **12th, chizhu** concatenated three 14B retrievers' embeddings and trained rerankers on 25 random candidates from the top 50, so the reranker never learns the retriever's order. **13th, qwenqwenqwen...** rose 13 places: Qwen2.5-Math-7B solved each question for the 14B retriever, then Qwen2.5-32B ranked 100 candidates listwise and Qwen2.5-72B the top 25, both fp16 loaded **one layer at a time** (about 500 of 540 minutes, no quantisation loss). **14th, eeee (rsi)** masked same-misconception in-batch negatives, generated 13,921 GPT-4o rows, and built a pointwise 32B that sees a shuffled list of about 30 candidates and reuses `past_key_values`; its out-of-distribution holdout tracked the board. **15th, iws** mined progressively (SFR, then 14B, then 32B, each mining the next one's top 200) with *random* negatives from that pool, since the target is recall@25.

![In-batch negatives: the hidden positive that 1st and 14th removed](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-18.webp)

**No writeup (16th to 20th).** mathminds, B.Z.Z.Z.L., Ilya Novoselskiy, LRKBY and JIN published nothing that the leaderboard links or that any of the 198 forum topics contains. Their methods are unknown.

## The other 15 writeups, ranks 26 to 396

**30 writeups found, all covered**: the 15 above, plus 15 more that the leaderboard links or the forum's 198 topics contain. One line each, grouped by approach.

**Own fine-tuned stack.** [26th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/monnu-26th-place-solution-public-14th) (monnu, public 14th) retrieved 160 candidates with SFR-Embedding-2_R and scored them with a yes/no Qwen 32B in vLLM, sampling 3 of 100 negatives per row to keep training cheap. [28th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551455) (retriever part, by Bootstrapping) found LLM-expanded misconception descriptions worth 0.017 LB and Qwen-32B-Instruct the best retriever (0.534 public, 0.489 private alone). [29th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/30th-place-solution-just-public-notebook-public-35) (卓世科技, posted as 30th) QLoRA-tuned a Qwen-72B, GPTQ-quantised it, and sorted a 9-option list by per-option logprobs. [31st](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/double-zeta-31st-place-solution) (Double Zeta) filled 4 of 8 distractors in each reranker training row from the roughly 900 unseen misconceptions: public fell 0.554 to 0.539, private rose 0.514 to 0.531. [132nd](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551419) (Chenyu Lin) had Qwen2-72B write about 2,000 questions and reranked only the top 5 with a 14B; his QuestionId split read 0.564 CV against 0.475 public. [175th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551415) (kuto) trained a Qwen 32B retriever and tuned his split to about 60% unseen; CV tracked public, and he still dropped on private.

**Public models, little or no training.** [63rd](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/552291) (Pasha Burnyshev) trained nothing and let QwQ-32B-Preview think for up to 1,500 tokens over the top 7: public 0.500 to 0.519, private 0.457 to 0.497, the opposite of 1st, 5th and 7th, who fine-tuned QwQ. [68th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/ktokunaga-68th-place-solution) (ktokunaga) fine-tuned a 32B but ran it in transformers (6.5 hours per pass): 0.503 / 0.464 to 0.529 / 0.493. [86th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/evan-arlian-86th-place-solution-just-using-public-) (Evan Arlian) concatenated three public 14B embeddings and let an untuned 32B reorder the top 9, numbered 1 to 9 because Qwen splits two-digit numbers. [94th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551396) (Serhii Parakhin) reranked only the top 3 over three shuffled orders, kept the pick only if all three agreed, and swapped ranks 1 and 2 when only the second was unseen. [113th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/552085) (kyotoman) averaged four public retrievers' embeddings with weights 0.4, 0.5, 0.4 and 0.1.

**Nearly zero-shot.** [64th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/bilzard-almost-zero-shot-solution-private-64h) (bilzard) trained only shallow MLP adapters on frozen GTE embeddings, in minutes, scaled unseen similarities by 1.247, and reranked with Qwen2.5-72B-AWQ: 0.559 public, 0.495 private.

**Efficiency track (CPU only).** 1st, [Dipam Chakraborty](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/dipam-chakraborty-efficiency-track-1st-place-solut) (33rd on the main board), SLERP-merged six full fine-tunes of Qwen2.5-0.5B; merging two lifted public 0.305 to 0.330, and his best private came from 3 merge steps, not the 4 he submitted. 2nd, [rsakata](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/552686), fine-tuned all-MiniLM-L6-v2 (22.7M parameters) on ten Qwen2.5-32B-written explanations per misconception, rotated each epoch: private 0.226 to 0.280. 3rd, [Ulrich G.](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/ulrich-g-efficiency-3rd-place-public-model-simple-) (396th main), kept a public gte-base model and re-sorted its top 25 with construct-to-misconception pointers built from train, splitting the pool into 1,623 seen and 964 unseen labels.

## What the forum taught everyone

![Public to private rank slope chart for the top 20](/imgs/blogs/kaggle-eedi-mining-misconceptions-solutions-8.webp)

- **The recipe thread.** sayoulala's "Some tricks for training LLM Recall Model" (171 votes) set the field's default retriever; [earlier baselines](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/534317) scored LB 0.189 to 0.246.
- **The long tail.** moth's ["Most misconceptions appear only once in train"](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/533920) made synthetic data and unseen handling the centre of the competition.
- **Fitting 70B on 2x T4.** Jagat Kiran's thread on running 70B-class models on two T4s and Ahmet Erdem's [logits-processor thread](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/546978) were plumbing 2nd place used directly. The [quantization for LLM serving post](/blog/machine-learning/model-serving/quantization-for-llm-serving) explains the 4-bit trade-off.
- **The dataset thread.** ["Private dataset accidentally shared by Eedi?"](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/550619) (63 votes) reported that a member of the eventual 7th-place team had requested a non-public Eedi dataset from a UMass NAACL paper. No host ruling appears in the thread; the 7th-place writeup does not mention using it.

**What the host did next.** Eedi's own [retrospective](https://www.eedi.com/news/from-wrong-answers-to-real-insights-how-we-used-a-kaggle-challenge-to-map-student-misconceptions) says the entries inspired early internal prototypes for helping teachers tag misconceptions. It gives no accuracy, latency or human-agreement figure, so there is no public evidence yet of how a 0.64 MAP@25 stack performs on live tagging.

**The shake-up was moderate.** The public top two finished 3rd and 7th; MTH 101 climbed from 6th to 1st. Within the top 20, 13th rose 13 places, 19th fell 7. Sixth place credited the host's balanced seen/unseen split across public and private. CQYR's 72B row is the lesson: a choice flat on 28% of the test was worth 0.025 on the other 72%.

## What did not work

Aggregated across the top-15 writeups, with who reported it. Hard negatives, QwQ, the 72B and synthetic reranker data are in the contradictions table above.

| Idea | Reported by | Note |
|---|---|---|
| Ensembling several 72B models | 13th | |
| LLM rewrites of positives for oversampling | 14th | |
| Rephrasing misconceptions for recall | 7th (recall "almost same") | 6th found it useful as TTA; Masaya's own 7th-place post also lists rephrasing among its score improvements, so its evidence is mixed |
| Other answer options, few-shot examples or step-by-step solutions in the reranker prompt | 14th; 5th; 13th | |
| Two-step 7B then 32B listwise | 5th | |
| Other single-token label sets (letter pairs, digits, hiragana) | 5th | |
| Concatenating or averaging many retriever vectors | 7th | 4th and 12th concatenated successfully |
| Full-data reranker | 7th | |
| fp16 rerankers with all LoRAs, quantised afterwards | 6th | |
| Qwen2.5-Coder | 12th | 10th used a Coder-14B retriever |
| LightGBM or CatBoost on top of reranker outputs | 12th | |
| 32B retriever over 14B | 13th (kept, but not best) | |
| Distilling 72B outputs | 10th (offline, not submitted) | 1st's teacher pseudo-labels worked |
| LoRA-merge "continuous fine-tuning" | 1st | |
| LoRA pretraining the question generator | 6th (hurt reasoning) | |

Most rows have a team on each side: the shared stack was strong, and the remaining gains were small and data-dependent.

## Lessons that transfer

1. **Spend the big model on the top of the list.** Under ${1/r}$, slot 1 is worth nine times slot 9. The winner ran a 72B on five candidates and a 14B on the rest, and the ablation shows the 72B adding 0.013 on top of everything else, while distillation into the 14B was worth 0.044 (1st place writeup).
2. **Generate synthetic data for the boundaries, not the labels.** Clustering misconceptions the model already confuses, then writing questions for the cluster, beat one-label-at-a-time generation, and the biggest single step in the ablation was teacher pseudo-labels on that data (1st place writeup).
3. **Label-side compute is free.** Explanations, rephrasings and embeddings of the labels happen offline and cost nothing in the nine hours (2nd, 6th and Efficiency 2nd place writeups).
4. **Choose the validation split by the axis the test will stress.** ConstructId (1st), SubjectId (5th), equal-weight seen/unseen (6th) and an out-of-distribution holdout (14th) all moved CV toward LB; QuestionId folds overstated performance on seen labels (1st, 5th and 6th place writeups).
5. **Prior correction is a measurement, so treat it like one.** The unseen boost was worth 0.036 private for 3rd place (0.564 to 0.600; shuffling the candidate order added the last 0.002), and the toy shows the same boost costing more than it gains when the prior is wrong (3rd place writeup).
6. **A weak retriever can be rescued by a deep reranker.** 5th place reranked 104 candidates behind a 1.5B retriever (5th place writeup).

For a deeper look at the reranker side, see [reranker models: training and fine-tuning](/blog/machine-learning/large-language-model/reranker-models-training-finetuning-case-studies); for the LoRA failure modes several teams hit, [debugging LoRA and PEFT](/blog/machine-learning/debugging-training/debugging-lora-and-peft).

### If you enter a competition like this

- Count labels with zero or one training row first; if many, the competition is about synthetic data.
- Validate on labels absent from training and report seen and unseen scores separately.
- One example per label per batch, or mask same-label negatives.
- Time 4-bit inference of your largest reranker in the real limit in week one.

The sibling post on [MAP: Charting Student Math Misunderstandings](/blog/machine-learning/learn-from-kaggle/kaggle-map-student-math-misunderstandings-solutions) covers the 2025 follow-up, where the input is a student's written explanation rather than a chosen option. The [PII Data Detection post](/blog/machine-learning/learn-from-kaggle/kaggle-pii-data-detection-solutions) is the other Wave 2 competition decided by LLM-written training data, and the [LMSYS post](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions) shows the same "fit a bigger model into the box" moves on a preference task.

## References

Ranks and scores are the final private standings from the [Kaggle leaderboard](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/leaderboard).

**Competition**

- [Overview](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics)
- [Most misconceptions appear only once](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/533920)
- [Early baselines](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/534317)
- [Logits processors](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/546978)
- [70B models on 2x T4](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/550223)
- [Dataset question](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/550619)
- [Test-size probing](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/550875)
- [Submission delays](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/550743)
- [Host retrospective](https://www.eedi.com/news/from-wrong-answers-to-real-insights-how-we-used-a-kaggle-challenge-to-map-student-misconceptions)
- [NeurIPS 2022 Eedi challenge](https://codalab.lisn.upsaclay.fr/competitions/5626)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | MTH 101 | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/mth-101-1st-place-detailed-solution) · [summary](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551402) | [code](https://github.com/rbiswasfc/eedi-mining-misconceptions) · [inference notebook](https://www.kaggle.com/code/conjuring92/eedi-a2-pipeline) · [synthetic dataset](https://www.kaggle.com/datasets/conjuring92/eedi-mcq-dataset) · [reasoning dataset](https://www.kaggle.com/datasets/conjuring92/eedi-cot-sonnet-6k) |  |
| 2nd | CQYR | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/cqyr-2nd-place-solution) · [comment thread](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551651) | [training code](https://github.com/wangqihanginthesky/Eedi_kaggle) · [inference notebook](https://www.kaggle.com/code/honglihang/2nd-place-inference-code) |  |
| 3rd | Waseda Pochi | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/waseda-pochi-3rd-place-solution-with-magic-boost) | [inference notebook](https://www.kaggle.com/code/threerabbits/eedi-11-21-myq14b-q32b-rerank-mod-novel-local-suf) |  |
| 4th | takoi & charmq & kami | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/takoi-charmq-kami-4th-place-solution) | [code (takoi)](https://github.com/TakoiHirokazu/kaggle-Eedi-4th-solution) · [code (charmq)](https://github.com/charmq00/kaggle_eedi_public) · [inference notebook](https://www.kaggle.com/code/charmq/eedi-pp040-ret15-exp345-341-348-multi-32b-ret-c015) | [slides](https://speakerdeck.com/rist/4th-place-solution-eedi-mining-misconceptions-in-mathematics) |
| 5th | Ebi & ktr | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/ebi-ktr-5th-place-solution) | [code](https://github.com/ebinan92/Eedi-5th-solution) |  |
| 6th | Nikita Babich | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/nikita-babich-6th-place-solution) |  |  |
| 7th | terekaerumasahmet | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/terekaerumasahmet-private-7th-public-2nd-place-sol) · [Masaya's part](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551430) |  | [talk deck](https://docswell.com/slide/53GLVL/684M19YR/download) |
| 8th | Yannan Chen | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/yannan-chen-8th-place-solution) | [training code](https://github.com/yannan90/kaggle-2024-Eedi-8th-place-training-code) |  |
| 9th | Study Hard | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/study-hard-private-9th-public-7th-place-solution) · [comment thread](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551420) |  |  |
| 10th | sayoulala | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/sayoulala-10st-place-solution-summary) · [recipe thread](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/543519) |  |  |
| 11th | H&Y&L | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/h-y-l-private-11th-public-9th-place-solution-summa) | [code](https://github.com/MilchstraB/Eedi) |  |
| 12th | chizhu | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/chizhu-12th-place-solution) |  |  |
| 13th | qwenqwenqwen... | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/qwenqwenqwenqwenqwenqwenqwenqw-13th-place-solution) |  |  |
| 14th | eeee (rsi) | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/eeee-rsi-14th-place-solution) |  |  |
| 15th | iws | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/iws-15th-place-solution) |  |  |
| 26th | monnu | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/monnu-26th-place-solution-public-14th) |  |  |
| 28th | Bootstrapping (retriever part) | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551455) |  |  |
| 29th | 卓世科技 (posted as 30th) | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/30th-place-solution-just-public-notebook-public-35) |  |  |
| 31st | Double Zeta | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/double-zeta-31st-place-solution) |  |  |
| 63rd | Pasha Burnyshev | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/552291) |  |  |
| 64th | bilzard | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/bilzard-almost-zero-shot-solution-private-64h) |  |  |
| 68th | ktokunaga | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/ktokunaga-68th-place-solution) |  |  |
| 86th | Evan Arlian | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/evan-arlian-86th-place-solution-just-using-public-) |  |  |
| 94th | Serhii Parakhin | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551396) |  |  |
| 113th | kyotoman | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/552085) |  |  |
| 132nd | Chenyu Lin | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551419) |  |  |
| 175th | kuto | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551415) |  |  |
| Efficiency 1st | Dipam Chakraborty | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/dipam-chakraborty-efficiency-track-1st-place-solut) |  |  |
| Efficiency 2nd | rsakata | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/552686) |  |  |
| Efficiency 3rd | Ulrich G. | [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/ulrich-g-efficiency-3rd-place-public-model-simple-) |  |  |

**Code and earlier work**

- [1st place: pointwise reranker model](https://github.com/rbiswasfc/eedi-mining-misconceptions/blob/main/code/ranker_pointwise/ranker_model.py)
- [1st place: listwise reranker dataset](https://github.com/rbiswasfc/eedi-mining-misconceptions/blob/main/code/ranker_listwise/ranker_dataset.py)
- [1st place: misconception clustering gist](https://gist.github.com/rbiswasfc/8d2bfec5c2a358e8beeb2df390111f9d)
- [1st place: fold split notebook](https://www.kaggle.com/code/conjuring92/eedi-fold-split-5folds)
- [1st place: AWQ calibration set](https://huggingface.co/datasets/rbiswasfc/eedi-awq-calibration)
- [2nd place: Linq-Embed-Mistral config](https://github.com/wangqihanginthesky/Eedi_kaggle/blob/main/src/3.retrieval/Pipeline1/Linq-Embed-Mistral/training/config/e032-mistral-synthetic-gen1-gen2-gen3.yaml)
- [2nd place: Qwen2.5-14B retriever training](https://github.com/wangqihanginthesky/Eedi_kaggle/blob/main/src/3.retrieval/Pipeline2/Qwen2.5-14B/step1_train_retriever_exp016.py)
- [4th place: exp341.py](https://github.com/TakoiHirokazu/kaggle-Eedi-4th-solution/blob/main/exp341.py)
- [4th place: exp345.py](https://github.com/TakoiHirokazu/kaggle-Eedi-4th-solution/blob/main/exp345.py)
- [5th place: training config](https://github.com/ebinan92/Eedi-5th-solution/blob/main/config/exp_gpu.yaml)
- [5th place: run_all.sh](https://github.com/ebinan92/Eedi-5th-solution/blob/main/run_all.sh)
- [5th place: listwise vLLM inference](https://github.com/ebinan92/Eedi-5th-solution/blob/main/src/inference_listwise_vllm.py)
- [8th place: inference notebook](https://www.kaggle.com/code/yannan90/eedi-recall-rerank-lb-0-601-pb-0-584)
- [9th place: inference notebook](https://www.kaggle.com/code/hinsay/kfold-recall-and-reranker)
- [10th place: public recall notebook](https://www.kaggle.com/code/sayoulala/use-llm-embedding-recall-infer)
- [KDD Cup 2024 AQA 1st place repo](https://github.com/BlackPearl-Lab/KddCup-2024-OAG-Challenge-1st-Solutions/tree/main/AQA)
- [KDD Cup 2024 AQA training script](https://github.com/BlackPearl-Lab/KddCup-2024-OAG-Challenge-1st-Solutions/blob/main/AQA/train/simcse_deepspeed_mistrial_qlora_argu.py)
- [Public Qwen2.5-14B retriever notebook](https://www.kaggle.com/code/anhvth226/eedi-11-21-14b)
- [vLLM 34B inference template](https://www.kaggle.com/code/cdeotte/infer-34b-with-vllm)
- [cdeotte's LMSYS post](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/521294)
- [atmaCup 17 first-place solution](https://www.guruguru.science/competitions/24/discussions/21027ff1-2074-4e21-a249-b2d4170bd516/)
- [FlagEmbedding reranker code](https://github.com/FlagOpen/FlagEmbedding/blob/master/FlagEmbedding/abc/finetune/reranker/AbsModeling.py)
- [intel/auto-round](https://github.com/intel/auto-round)
- [Qwen GPTQ troubleshooting](https://qwen.readthedocs.io/en/latest/quantization/gptq.html#troubleshooting)
- [Multiple-negatives ranking loss](https://sbert.net/docs/package_reference/sentence_transformer/losses.html#multiplenegativesrankingloss)
- [Anthropic metaprompt notebook](https://github.com/anthropics/anthropic-cookbook/blob/main/misc/metaprompt.ipynb)
- [How to synthesize data (Answer.AI)](https://www.answer.ai/posts/2024-10-15-how-to-synthesize-data.html)
- [Synthetic math dataset (Preferred Networks, Japanese)](https://tech.preferred.jp/ja/blog/llm-synthetic-dataset-for-math/)

**Papers**

- [Novice Learner and Expert Tutor (2023)](https://arxiv.org/abs/2310.02439)
- [Setwise zero-shot ranking (2023)](https://arxiv.org/abs/2310.09497)
- [FIRST (Reddy et al., 2024)](https://arxiv.org/abs/2406.15657)
- [Automated Distractor Generation for Math Questions (Feng et al., 2024)](https://arxiv.org/abs/2404.02124)
- [Pairwise Ranking Prompting (Qin et al., 2023)](https://arxiv.org/abs/2306.17563)
- [Zero-Shot Question Generation for Passage Retrieval (Sachan et al., 2022)](https://arxiv.org/abs/2204.07496)

**Related posts on this blog**

- [Kaggle LLM Science Exam](/blog/machine-learning/learn-from-kaggle/kaggle-llm-science-exam-solutions)
- [Kaggle MAP: Student Math Misunderstandings](/blog/machine-learning/learn-from-kaggle/kaggle-map-student-math-misunderstandings-solutions)
- [Kaggle PII Data Detection](/blog/machine-learning/learn-from-kaggle/kaggle-pii-data-detection-solutions)
- [Kaggle LMSYS Chatbot Arena](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions)
- [Sampled softmax and contrastive losses](/blog/machine-learning/recommendation-systems/sampled-softmax-and-contrastive-losses-for-retrieval)
- [The recommendation funnel](/blog/machine-learning/recommendation-systems/the-recommendation-funnel-retrieval-ranking-reranking)
- [Synthetic data generation](/blog/machine-learning/training-data/synthetic-data-generation)
- [Weight-only quantization](/blog/machine-learning/edge-ai/llm-quantization-weight-only-gptq-awq)
- [Distilling LLMs and reasoning](/blog/machine-learning/edge-ai/distilling-llms-and-reasoning)
- [Prefix caching and RadixAttention](/blog/machine-learning/model-serving/prefix-caching-and-radixattention)
- [Quantization for LLM serving](/blog/machine-learning/model-serving/quantization-for-llm-serving)
- [Reranker models](/blog/machine-learning/large-language-model/reranker-models-training-finetuning-case-studies)
- [Debugging LoRA and PEFT](/blog/machine-learning/debugging-training/debugging-lora-and-peft)
