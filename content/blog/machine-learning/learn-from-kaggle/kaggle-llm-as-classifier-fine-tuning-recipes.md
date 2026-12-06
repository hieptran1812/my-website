---
title: "LLMs as classifiers on Kaggle: the fine-tuning recipes nine competitions actually used"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "How top Kaggle teams turned Gemma, Qwen, Llama and Mistral into classifiers across LMSYS, WSDM, MAP, Jigsaw, Eedi, Science Exam, DAIGT, PII and Make Data Count: heads versus label-token logits, LoRA settings exactly as reported, truncation, swap TTA, pseudo-labels, cascades, training on test examples, CV and distillation."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "lora", "text-classification", "knowledge-distillation", "pseudo-labeling", "test-time-augmentation", "fine-tuning"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 23
---

> **TL;DR.** Across nine Kaggle text competitions, the top teams converged on one shape: a 7B to 32B decoder with LoRA, a readout that is either a new classification head or the logits of existing label tokens, TTA spent on uncertain rows, soft labels from 70B-class teachers, and 8-bit or 4-bit weights. The hyperparameters did not converge: reported LoRA ranks run from 8 to 1024 and learning rates from 4e-6 to 5e-4. This post tabulates what teams *said they used* and recommends no default nobody published. 122 writeups found in the top 20 of the nine boards, all covered.

Every competition here asks one question in a different costume: given some text, output a probability over a small set of labels. LMSYS wants "A wins, B wins, tie", Jigsaw wants "violates the rule or not", MAP wants one of 65 misconceptions. In each, the top of the board was held by a model built to *generate text*. The engineering is in that gap: making a next-token predictor emit a calibrated class distribution inside a fixed, internet-off notebook, usually two T4s for 9 to 12 hours.

The mental model below: one backbone, three places for the label to come out. Which one won depended on the inference engine more than on accuracy.

![Three ways to read a class label out of a decoder LLM: a new classification head, restricted label-token logits, or per-candidate scoring](/imgs/blogs/kaggle-llm-as-classifier-fine-tuning-recipes-1.webp)

Every hyperparameter below is quoted as a team wrote it, every count is recounted from the per-competition technique matrices, and "?" means the writeups are silent. Writeups not discussed in a technique section get one line each in section 11. For the notebook contract itself, see [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work).

## 1. Three readouts, and why the engine picked one

**Readout (a): a classification head.** `AutoModelForSequenceClassification` bolts a random linear layer onto the last token's hidden state. It was unanimous in [LMSYS Chatbot Arena](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions): all 10 top-20 writeups used a head, none used label-token logits. 1st (BlackPearl) used the stock head; 2nd (Rist) swapped in `Dropout, Linear(h, h/2), Dropout, GELU, Linear(h/2, 3)`; 16th (Chris Deotte) trained three heads (preference plus the identity of model A and model B), worth 0.891 to 0.890 in log loss. Heads need not read only the last token: Make Data Count 20th (Kawsar Hossain) mean-pooled the whole input and the target span of a QLoRA Qwen2.5-3B, then gated them through a GELU head. In Jigsaw, where Yes/No tokens dominated, only 8th (Unsloth QLoRA Qwen3-14B with a sequence-classification head) and 15th (a Gemma2-2B classifier inside a seven-model ensemble) used heads.

![Readout (a): a new linear head reads the last token's hidden state and emits three class logits; the vocabulary head is dropped](/imgs/blogs/kaggle-llm-as-classifier-fine-tuning-recipes-8.webp)

The head starts random, and an engine that returns only vocabulary logits cannot serve it.

**Readout (b): label-token logits.** Keep the language-model head. Put the options in the prompt, read the logits of `A` and `B` (or `Yes` and `No`) at the last position, and softmax over just those.

```python
# Illustrative toy, not any team's code.
import numpy as np

def softmax(z):
    z = np.asarray(z, dtype=float) - np.max(z)
    e = np.exp(z)
    return e / e.sum()

# The lm_head already scores every vocabulary token at the last position.
rng = np.random.default_rng(0)
vocab_logits = rng.normal(0.0, 1.0, size=32_000)   # stand-in for one forward pass
LABEL_IDS = {"A": 330, "B": 365}                     # toy token ids
vocab_logits[LABEL_IDS["A"]] = 4.1
vocab_logits[LABEL_IDS["B"]] = 3.2

# Keep only the label tokens and renormalise: a 2-way classifier for free.
pair = softmax([vocab_logits[i] for i in LABEL_IDS.values()])
print("label-token readout  P(A), P(B) =", pair.round(3))
# In training, the loss is cross-entropy over these two logits only
# (WSDM 4th: "between A and B logits only"), not the full vocabulary.
```

```console
label-token readout  P(A), P(B) = [0.711 0.289]
```

A two-way softmax of a 0.9 logit gap is sigmoid(0.9) = 0.711. No new parameters, no random head to warm up.

![Readout (b): of about 32k vocabulary logits only the label tokens are kept and renormalised, a toy 4.1 versus 3.2 gap becomes 0.711 versus 0.289](/imgs/blogs/kaggle-llm-as-classifier-fine-tuning-recipes-9.webp)

**Readout (c): one score per candidate.** When the label set is large or varies per question, score each candidate. [MAP](/blog/machine-learning/learn-from-kaggle/kaggle-map-student-math-misunderstandings-solutions) 1st place (tascj) took "last-token hidden state of prefix+suffix_i, Linear(hidden,1), logits over candidates, cross-entropy". [Eedi](/blog/machine-learning/learn-from-kaggle/kaggle-eedi-mining-misconceptions-solutions) 1st (MTH 101) scored each misconception as `logit("Yes") - logit("No")` with the `lm_head` frozen. [Science Exam](/blog/machine-learning/learn-from-kaggle/kaggle-llm-science-exam-solutions) 1st (H2O) used one binary sample per (question, option).

![Readout (c): the question is encoded once as a shared prefix, each candidate label is a short suffix scored to one logit, and a softmax runs across candidates](/imgs/blogs/kaggle-llm-as-classifier-fine-tuning-recipes-10.webp)

The shared prefix makes (c) affordable: the long question is encoded once, and each candidate adds a few tokens.

Why did the field drift from (a) to (b) in 2025? vLLM. [WSDM](/blog/machine-learning/learn-from-kaggle/kaggle-wsdm-cup-multilingual-arena-solutions) 3rd (PLaMo) chose "CausalLM, not SequenceClassification" to re-use the Eedi 1st-place pipeline under vLLM. MAP 2nd turned 65 classes into letters `A..BM` "so vLLM could serve it in time". MAP 7th is the cleanest statement: classification heads "scored similarly but logits allowed fast vLLM inference". MAP 10th found a third route, serving the backbone with vLLM `task="embed"` and applying the FP16 head outside it. Jigsaw 3rd (Sergio Manuel Papadakis) took that to its end: LLM last-token embeddings fed into per-rule LightGBM, XGBoost and SVC models, so the LLM became a feature extractor.

## 2. The cross-competition comparison

"Writeups" is how many of the top 20 published a method; matrix counts are out of that number.

| Competition | Metric | Writeups | Dominant readout | Typical backbone | What made it a classifier problem |
|---|---|---|---|---|---|
| [LMSYS](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions) | 3-class log loss | 10 | Seq-cls head (10/10) | Gemma-2-9B (10/10) | Calibrated A/B/tie probabilities |
| [WSDM Cup](/blog/machine-learning/learn-from-kaggle/kaggle-wsdm-cup-multilingual-arena-solutions) | Accuracy | 8 | Split: head 4, A/B tokens 4 | Qwen2.5-14B (7/8) | Binary winner, multilingual, long inputs |
| [Science Exam](/blog/machine-learning/learn-from-kaggle/kaggle-llm-science-exam-solutions) | MAP@3 | 17 | DeBERTa multiple-choice (15/17) | DeBERTa-v3, 7B readers | Rank 5 options given retrieved context |
| [DAIGT](/blog/machine-learning/learn-from-kaggle/kaggle-detect-ai-generated-text-solutions) | ROC AUC | 14 | DeBERTa (10/14), 7B in 3/14 | Mistral-7B, DeBERTa-v3 | Human vs machine essay |
| [PII](/blog/machine-learning/learn-from-kaggle/kaggle-pii-data-detection-solutions) | Micro F5 | 13 + 1 trick post | Token-classification head (13/13) | DeBERTa-v3-large | BIO tags, recall-weighted |
| [Eedi](/blog/machine-learning/learn-from-kaggle/kaggle-eedi-mining-misconceptions-solutions) | MAP@25 | 15 | Yes/No or option tokens (15/15) | Qwen2.5-32B reranker (13/15) | Retrieve then rerank about 2.5k labels |
| [MAP](/blog/machine-learning/learn-from-kaggle/kaggle-map-student-math-misunderstandings-solutions) | MAP@3 | 14 | Both: head 8, tokens 9 | Qwen3/Qwen2.5 14B to 32B | 65 labels, few per question |
| [Jigsaw Rules](/blog/machine-learning/learn-from-kaggle/kaggle-jigsaw-agile-community-rules-solutions) | Per-rule AUC | 15 | Yes/No token (11/15) | Qwen3 4B to 14B | Unseen rules, train on test examples |
| [Make Data Count](/blog/machine-learning/learn-from-kaggle/kaggle-make-data-count-solutions) | F1 | 15 | Rules and lookups first; LLM fine-tuned by 5/15 | Qwen2.5 7B to 32B, MedGemma-4B | Primary vs Secondary type of each cited dataset |

![Cross-competition matrix: nine competitions against eight classifier recipe choices, with N of M counts](/imgs/blogs/kaggle-llm-as-classifier-fine-tuning-recipes-16.webp)

Read it by column. LoRA (LMSYS 8/10, Eedi 15/15, MAP 11 of 12 known) and low-bit inference past 14B (Eedi 12/15, MAP 9 of 9 known) are nearly solid; the readout columns flip by year. PII and DAIGT are the control group: in PII every writeup used DeBERTa-v3-large with a token head, and in DAIGT 7B classifiers worked for one team. Make Data Count is the third control: the label came mostly from corpus lookups, and only 5 of 15 fine-tuned an LLM.

## 3. LoRA settings, exactly as reported

These are settings teams *published*. None is a recommendation; the spread is the point.

| Competition, rank, team | Method | r | alpha | lr | Epochs | Other stated detail |
|---|---|---|---|---|---|---|
| LMSYS 1st, BlackPearl | LoRA 9B, QLoRA 70B/72B | 64 | 128 | 5e-5 (distill), 1e-5 (post-pretrain) | 2 | All linear, global batch 64 |
| LMSYS 4th, CAST | LoRA bf16 | 64 | 16 | ? | ? | Dropout 0.05 |
| LMSYS 9th, Ebi | LoRA (Gemma) | 32 | 64 | 8e-5 | 1 | All linear, global batch 16 |
| LMSYS 13th, heartkilla | QLoRA 4-bit, stage 3 | 32 | 32 | ? | ? | q/k/v/o, rsLoRA "~0.02 gain" |
| LMSYS 18th, Shelton | LoRA | 64 | 32 | 1e-5 | 1 | No frozen layers (public notebook froze 16) |
| WSDM 1st, whitefebruary | Full fine-tune | n/a | n/a | 4e-6 peak | ? | ZeRO-3, 50 warm-up steps |
| WSDM 5th, Just doing | LoRA fp16 | 64 | 128 | 1e-5 (A), 5e-5 (B) | 1 | LoRA+ style split, batch 16 |
| WSDM 12th, monsaraida | QLoRA | 8 | ? | 2e-4 | 1 | |
| DAIGT 1st | (Q)LoRA, seq-cls | 64 | 16 | ? | ? | q/k/v/o, dropout 0.1 |
| Eedi 5th, Ebi & ktr | LoRA | 24 | 48 | 5e-5 | 1 | Global batch 8, Unsloth |
| Eedi 7th | LoRA | 8 | 16 | 1e-4 | 2 | |
| Eedi 8th, Yannan Chen | 4-bit + LoRA incl. lm_head | 32 | 64 | 5e-4 | 4 | wise-FT merge alpha 0.8 |
| MAP 1st, tascj | Full fine-tune | n/a | n/a | 1e-5 | 1 | Batch 32, offloaded Adam |
| MAP 8th, Takashi Someya | LoRA | 16 | 16 | 2e-4 | 3 | All 7 projections, batch 12 |
| MAP 9th, kanto-kaggler | LoRA | 32 | 64 | 1e-4 | 2 | Batch 8 x accum 2 |
| MAP 10th, Liwen Zheng | 4-bit NF4 LoRA | 64 | 128 | 1e-4 | 3 to 4 | Score head saved |
| Jigsaw 5th, Flash | LoRA | 256 | 32 | about 2e-4 | ? | paged_adamw_8bit, cosine |

![Census of the 16 published LoRA ranks: 6 of 16 at r=64, the rest spread from 8 to 1024](/imgs/blogs/kaggle-llm-as-classifier-fine-tuning-recipes-17.webp)

The mode is r=64 (6 of the 16 published ranks), but the figure is a census, not a curve: the lowest stated rank (8, WSDM 12th and Eedi 7th) and the highest (1024, LMSYS 16th, worth +0.002) both finished near gold. MAP 8th wrote that "r and alpha did not matter; LoRA beat full FT" in his runs. LMSYS 3rd (Raja) found rsLoRA, LoRA+, DoRA and full tuning "not clearly better". One setting does repeat: of the 14 rows that state an epoch count, 11 trained for one or two epochs. Target modules split between all linear layers (LMSYS 1st and 9th, MAP 8th and 9th, Jigsaw 5th) and attention only (LMSYS 13th, DAIGT 1st).

The real lesson is a coupling, measured by Chris Deotte in LMSYS 16th.

![LMSYS 16th place measured best LoRA alpha at three learning rates: higher lr, smaller best alpha](/imgs/blogs/kaggle-llm-as-classifier-fine-tuning-recipes-18.webp)

At lr 2e-4 the best alpha was 4 "at every rank"; at 6e-5 it was 64; at 2e-5 it was 192. His explanation: the effective backbone learning rate is alpha/r times the head learning rate, so alpha and lr are one knob, not two. So copy a row whole; mixing alpha from one row with lr from another breaks it. WSDM 3rd adds the failure mode at the edge: lr 1e-4 gave 0.7051 CV, and "lr 1.4e-4 collapses to 0.508", which is chance on a binary task. For the scaling factor's mechanics, see the [LoRA and QLoRA explainer](/blog/machine-learning/reinforcement-learning/lora-qlora-for-rlhf).

## 4. Max length and truncation: which tokens you throw away

Arena inputs are a prompt plus two long responses, often multi-turn. Every top team made an explicit truncation decision, and they disagreed.

![Three truncation strategies on a multi-turn conversation: left truncation, middle cut per field, and a per-field token budget](/imgs/blogs/kaggle-llm-as-classifier-fine-tuning-recipes-6.webp)

- **Keep the end.** 5 of 10 LMSYS writeups explicitly kept the end of the conversation. LMSYS 9th set `truncation_side="left"` at 1536 tokens in training and 1792 at inference; 16th's improvement ladder ended with "truncate left" as the step that reached 0.885 log loss.
- **Cut the middle of each field.** WSDM moved this way: 1st used "proportional truncation from the middle of each field", 2nd truncated "in the middle in proportion to length", and 12th inserted a `(snip 123 chars)` marker. WSDM 5th is the one team that measured the choice: mid-cut 0.6938 against left-cut 0.6907.
- **Budget per field.** LMSYS 4th trained at 2048 and inferred at 3072; when the last round overflowed, the remaining budget split 20% prompt, 40% A, 40% B, and the round was dropped if fewer than 80 tokens remained.

Two patterns repeat. **Infer longer than you train**: LMSYS 4th (2048 to 3072), LMSYS 9th (1536 to 1792), WSDM 5th (4096 to 8192 with CPU offload), Science Exam 13th (256 to 768), DAIGT 3rd (256 to 1512). And longer is not always better: WSDM 6th found "3072 gave nothing" over 2500; DAIGT 13th said "longer hurt LB". In PII, 5th found longer won on private while shorter won CV and public.

## 5. Swap TTA: averaging out position bias

A pairwise judge tends to prefer whichever answer it reads first. Scoring both orders and averaging cancels that bias.

```python
# Illustrative toy, not any team's code: a 3-way judge with a first-position bias.
import numpy as np

def softmax(z):
    z = np.asarray(z, dtype=float) - np.max(z)
    e = np.exp(z)
    return e / e.sum()

def predict(first, second):
    """Returns [first wins, second wins, tie]; favours whoever is shown first."""
    quality = {"A": 1.0, "B": 0.4}
    bias = 0.5
    return softmax([quality[first] + bias, quality[second], 0.2])

p_ab = predict("A", "B")              # [A wins, B wins, tie]
p_ba = predict("B", "A")              # [B wins, A wins, tie] in swapped order
p_ba_flipped = p_ba[[1, 0, 2]]        # map back to [A wins, B wins, tie]
p_tta = (p_ab + p_ba_flipped) / 2

print("original order       ", p_ab.round(3))
print("swapped, flipped back", p_ba_flipped.round(3))
print("swap-TTA average     ", p_tta.round(3))
print("position-bias gap on A:", round(float(p_ab[0] - p_ba_flipped[0]), 3))
```

```console
original order        [0.623 0.207 0.17 ]
swapped, flipped back [0.425 0.384 0.191]
swap-TTA average      [0.524 0.296 0.18 ]
position-bias gap on A: 0.198
```

The same pair gets P(A wins) of 0.623 or 0.425 depending only on order, a 0.198 swing.

![Swap TTA with the toy numbers above: score both orders, flip the swapped labels back, average; P(A wins) 0.623 and 0.425 become 0.524](/imgs/blogs/kaggle-llm-as-classifier-fine-tuning-recipes-19.webp)

All 10 LMSYS writeups used A/B swapping in some form, but not all as TTA. LMSYS 2nd put both orders in one optimiser step ("full swap", worth 0.003); 5th and 9th trained a second model on swapped data instead; 3rd's flip TTA was worth about 0.007. WSDM teams rationed it: 1st ran the swapped pass on "the 33% most uncertain rows", 3rd on 25%, 12th on the "40% of rows closest to 0.5". WSDM 6th found "TTA (no effect for sequence classification)".

Multi-option tasks use order TTA instead (4 of 15 Eedi writeups, including 2nd's reversed candidate order and 6th's, Nikita Babich, rephrased misconceptions). It is not free money. Science Exam 1st found option-order TTA "helped but was shaky, never beat binary", and MAP 10th lists TTA as not working.

## 6. Pseudo-labels and distillation from a bigger model

The most transferable recipe: train a model too big for the notebook, use it to label data, train one that fits on those soft labels.

![Out-of-fold teacher distillation: five 70B-class teachers make soft labels, a 9B or 14B student learns them, then is quantised to fit the notebook](/imgs/blogs/kaggle-llm-as-classifier-fine-tuning-recipes-7.webp)

LMSYS 1st trained Llama-3-70B and Qwen2-72B per fold, collected out-of-fold class distributions, and distilled them into Gemma-2-9B, averaged the five fold adapters into one and quantised to GPTQ 8-bit. WSDM 1st did the same with five Qwen2.5-72B teachers into Qwen2.5-14B, with a loss of "weighted CE + KL + cosine". WSDM 3rd found something cheaper: "self-distillation from the 14B's own logits matched 72B distillation", with temperature 5 and soft-loss weight 0.9. In MAP, 12th called distillation "the biggest single gain (+0.003 to +0.005)".

It also failed most often when copied: among 10 LMSYS writeups, 1 success and 3 failures (3rd "couldn't get it right"; 13th, distilling from Gemma-27B, "should have tried distilling from an ensemble of large models"; 19th found no working method). WSDM 6th found it helped Gemma-2-9B but not Qwen2.5-14B.

Pseudo-labels are the sibling: WSDM 6th's 560k from a Gemma-2-9B labeller alone reached above 0.693; Jigsaw 11th moved private 0.92579 to 0.92734 with hard test pseudo-labels; DAIGT 3rd took private 0.893 to 0.927 with about 1k confident test pseudo-labels. Yet LMSYS 13th, Jigsaw 8th and Jigsaw 17th list it as not working, and LMSYS 3rd found it "loosened CV-LB correlation". The theory behind the loss terms is in the [LLM distillation deep-dive](/blog/machine-learning/large-language-model/distillation-in-llm).

![Pseudo-label loop: a trained model labels unlabelled text, only confident rows are kept, and they rejoin the training set; reported gains and reported failures side by side](/imgs/blogs/kaggle-llm-as-classifier-fine-tuning-recipes-11.webp)

Two of the three measured wins labelled the test rows themselves (DAIGT 3rd, Jigsaw 11th). The failures come without enough detail to say why, so treat pseudo-labels as an experiment, not a default.

## 7. CV schemes: what the winners trusted

| Competition, team | Split | Stated reason or result |
|---|---|---|
| LMSYS 1st | 5 folds | CV and LB "very consistent" |
| LMSYS 2nd | StratifiedGroupKFold by prompt, 20% held out | Same prompt never in train and val |
| Eedi 1st | GroupKFold on ConstructId | QuestionId "too optimistic", SubjectId "too pessimistic" |
| Eedi 5th | GroupKFold(SubjectId), 5 folds | CV 0.626 vs LB 0.633 |
| MAP 1st | 5 folds x 5 seeds, hardest fold kept | "Trust loss over MAP@3" |
| MAP 5th | StratifiedGroupKFold by StudentExplanation | CV-LB correlation "almost completely disappeared" above about 0.947 |
| Jigsaw 1st | Public LB as validation | Test examples were the training data |
| DAIGT 4th, 8th, 13th | Effectively none | "they all had perfect CV scores" |

The group key matters most: Eedi 1st tried three granularities and picked the middle one, guarding against near-duplicates across the split (see [cross-validation done wrong](/blog/machine-learning/debugging-training/cross-validation-done-wrong)). Where no honest split existed, teams said so and leaned on seeds or the public board.

![Choosing the CV group key in Eedi: split by question and near-duplicates leak (optimistic), split by subject and folds lose whole topics (pessimistic), split by construct in between](/imgs/blogs/kaggle-llm-as-classifier-fine-tuning-recipes-12.webp)

## 8. Cascades: the big model only sees the hard rows

A 9-hour notebook cannot run a 32B or 72B classifier on every row, but most rows are easy. Score everything cheaply, read the confidence, and pass only the uncertain rows up.

![Uncertainty pyramid from MAP 18th: small models score every row, larger models re-score only the 50%, 10% and 6% most uncertain rows with rising weight](/imgs/blogs/kaggle-llm-as-classifier-fine-tuning-recipes-13.webp)

MAP 18th (Chris Deotte) built the purest version, a "pyramid" distilled from about 1,000 trained models: small models on 100% of rows, medium on the 50% most uncertain at 2x weight, large on 10% at 4x, extra-large on 6% at 8x. WSDM 7th (Team Turing) cascaded gemma-2-9b to Qwen2.5-14B to Qwen2.5-32B or Mistral-Small-24B, and published the price list: per 512 rows under vLLM, gemma-2-9b at 4096 tokens took 6.5 minutes and Qwen2.5-32B GPTQ at 2048 took 20. Make Data Count 4th routed the uncertain 50% of DOIs and 20% of accessions from Qwen2.5-14B to 32B, and the hardest on to 72B. MAP 3rd did the same.

In the Science Exam, 5 of 17 writeups ran a confidence cascade (2nd, 3rd, 5th, 6th, 7th), and all five finished in the top 7. 5th ran Mistral-7B on every question and Llama-2-70B only on the least-confident slice; 6th sent the top 5% by entropy to a 70B; 7th dropped every question whose DeBERTa max probability exceeded 0.7 before the LLM stages. The rationed swap TTA of section 5 is the same idea with a second pass of the same model.

## 9. Training on the test set's own examples

Jigsaw Agile Community Rules broke the usual contract. Test rules were unseen, but each shipped with labelled positive and negative example comments, so the fine-tune moved inside the submission notebook: 14 of 15 writeups trained on those test examples. 1st (Guanshuo Xu) ran online Unsloth LoRA SFT of six models (Qwen3-14B, 8B and 4B, Qwen2.5-14B, Llama3.1-8B and the 400M Ettin encoder) with the loss on the Yes/No token only, then blended per rule after rank normalisation. 6th (ducnh279) trained Qwen3-14B, Qwen3-8B and Qwen3Guard-Gen-4B jointly with deep mutual learning, online distillation among peers when no bigger teacher fits in the time.

![Training on the test set's examples in Jigsaw: each unseen rule arrives with labelled example comments, the LLM is fine-tuned on them inside the notebook, then scores the test comments under that rule](/imgs/blogs/kaggle-llm-as-classifier-fine-tuning-recipes-14.webp)

Training inside the time limit makes it a budget problem. 9th (lllleeeo + mango) went from 7.5 hours on 2 GPUs to 2.5 hours on 1 GPU by switching to Unsloth (0.920), and to 2.1 hours (0.922) by dropping the subreddit from the prompt, as 9 of 15 writeups did. Validation flips too: 7 of 15 trusted the public board without local CV, because the test examples were the training data.

## 10. Case studies

**1. Eedi 9th: head versus yes-logit, confounded.** Study Hard ran a 14B binary classifier and a Qwen2.5-32B causal LM reading the "yes" token logit. The 32B yes-logit model scored 0.571 private against 0.542 for the classifier, and the 14B classifier was dropped for speed. That is not "token logits beat heads by 0.029": the models differ in size. The only clean same-size comparison in the set is MAP 7th, who found the two readouts "scored similarly".

**2. WSDM 4th: picking quantisation by CV.** KiMi Lab scored the same student both ways. GPTQ 8-bit: CV 0.713, public 0.703, private 0.714. AWQ 4-bit: CV 0.710, public 0.708, private 0.709. Public favoured AWQ by 0.005; they picked GPTQ on CV and it won private by 0.005. LMSYS 9th likewise chose 8-bit ("no score loss"). For the quantisation formats themselves, see [quantization in LLMs](/blog/machine-learning/large-language-model/quantization-in-llm).

![WSDM 4th scored the same student as GPTQ 8-bit and AWQ 4-bit: public favoured AWQ by 0.005, CV favoured GPTQ, and private agreed with CV by 0.005](/imgs/blogs/kaggle-llm-as-classifier-fine-tuning-recipes-15.webp)

**3. DAIGT: when the 7B classifier loses.** 12th trained a Mistral-7B classifier on 82k essays at more than 10 hours per epoch on a 3090 Ti and got LB 0.642; 13th's 7B fine-tune reached 0.69 private. 1st place's Mistral-7B LoRA worked (best single model 0.984 private) on a far larger and more diverse generated corpus. The classifier recipe was the same; the data was not.

## 11. Every other writeup, one line each

The 54 writeups quoted above carried the recipes. The other 68 in the nine top-20 tables are grouped here by how they used, or skipped, an LLM classifier; all are linked in the References.

**Science Exam, encoder readers (8).** Retrieval engineering plus a DeBERTa reader: 4th Preferred Scantron (in-kernel Elasticsearch), 10th kami (one DeBERTa-large), 12th kaggle is few shot learner (56M-vector Faiss), 14th Maxim Tsygankov (750k GPT-3.5 questions), 15th Life is full of surprise (SimCSE retrievers), 17th Sadge (own wiki parse), 18th Chan Kha Vu (54.5M-vector index) and 20th SkyFish Up Up. **Science Exam, LLM beside the encoders (3):** 3rd Podpall (70B on hard questions), 11th ScienceGPT (a Llama-2-7B LoRA) and 19th steubk (zero-shot orca-mini-v3-70B yes/no).

**DAIGT (9).** Encoders on large generated corpora: 2nd Guanshuo Xu (500k SlimPajama pairs), 5th Linguistic Ninjas (DeBERTa and Mamba, 1.7M rows), 7th Hao Mei (base-model essays) and 9th LLMLab (TF-IDF plus encoders). LLMs as feature extractors, not classifiers: 6th Davide Cozzolino (Phi-2 entropy into a one-class SVM), 8th Abdullah Meda (GPT-2 perplexity) and 14th takaito (a RoBERTa detector as a GBM feature). Fine-tuned 7B classifiers in a blend: 18th ai galvatron (0.6 Mistral/Llama-7B, 0.4 TF-IDF) and 19th Darek Kłeczek (a Mistral-7B QLoRA among many models).

**PII (13).** All DeBERTa token classifiers; LLMs only wrote training essays: 1st Fold Zero (ten variants, distillation), 2nd dott (O-probability scaled down), 3rd Rai (one model), 4th (Llama-3-70B essays), 6th Yusuke Nakayama (own Mistral generator), 7th Mike & Wasjaip (14 public checkpoints), 8th Amed, 9th (a DeBERTa-v2-xlarge LoRA), 11th (one trick: keep newlines in addresses, +0.003), 12th GoGo, 13th Yuki Okumura (focal loss), 14th M & Y & K and 18th Dileep Jayamal (drop 30% of O tokens).

**Eedi rerankers (6).** 3rd Waseda Pochi (six LoRAs on a 32B-AWQ reranker, LB-probed boost), 4th takoi & charmq & kami (fold-LoRA averaging), 11th H&Y&L (three-stage curriculum), 12th chizhu (random 25-of-50 subsets), 13th qwenqwen (32B listwise, then 72B layer by layer) and 15th iws (trained on 2 to 25 random options).

**MAP (6).** 3rd monsaraida & Masaya (Qwen3-14B multi-task head plus CausalLM over the question's labels), 4th THLUO (pointwise Yes/No reranker distilled from a 72B), 6th Manan Jhaveri (37-class QLoRA heads), 13th iws (head plus listwise CausalLM), 15th You've Already Won (heads over question-valid labels) and 18th Chris Deotte (the pyramid above).

**Jigsaw (8).** 2nd ^^ (majority-vote label cleaning, four 4-bit LoRAs), 3rd Sergio Manuel Papadakis (embeddings into trees, above), 4th Dream Team (single-token logit, soft labels from vote ratios), 7th ktr (shieldgemma-9b best single), 9th lllleeeo + mango (small TTT LLMs plus encoders), 12th losingself (800k soft-labelled comments into DeBERTa), 13th ISE@JNU-1 (cross-rule negatives) and 18th YF (multiple-choice pretraining, then Yes/No).

**Make Data Count (15).** Fine-tuned LLM classifiers: 2nd Mohsin and Nikhil (MedGemma-4B LoRA), 4th the NVIDIA team (agent-made labels, cascade), 7th (Gemini labels distilled into 7B and 14B), 8th zhang2dog (Qwen2.5-32B) and 20th Kawsar Hossain. No fine-tune reported: 1st Ali / Kea (CatBoost plus zero-shot Qwen2.5-Coder-32B), 5th cm391, 9th flash attention, 11th Have Hope, 12th choya & Okumura & takai, 13th RB, NB, BD and 15th idk. No LLM: 3rd BRBR (DeBERTa), 6th Team and 10th Khoi Nguyen (rules).

## When to reach for an LLM classifier, and when not to

Reach for a decoder classifier when the label needs reasoning over long, varied text and a 70B-class teacher can label more data than you have. Use label-token logits if you serve with vLLM, a head if you serve with plain transformers. Copy settings rows whole, retune alpha with the learning rate, and spend TTA only on uncertain rows.

Skip it for span tagging (PII), surface-statistics signals (DAIGT) and lookups (Make Data Count), where encoders and rules won.

## References

**Competition**

- [LMSYS Chatbot Arena](https://www.kaggle.com/competitions/lmsys-chatbot-arena)
- [WSDM Cup Multilingual Chatbot Arena](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena)
- [Kaggle LLM Science Exam](https://www.kaggle.com/competitions/kaggle-llm-science-exam)
- [LLM Detect AI Generated Text](https://www.kaggle.com/competitions/llm-detect-ai-generated-text)
- [PII Data Detection](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data)
- [Eedi Mining Misconceptions](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics)
- [MAP Charting Student Math Misunderstandings](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings)
- [Jigsaw Agile Community Rules](https://www.kaggle.com/competitions/jigsaw-agile-community-rules)
- [Make Data Count: Finding Data References](https://www.kaggle.com/competitions/make-data-count-finding-data-references)

**Writeups by rank**

- LMSYS 1st, BlackPearl: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527629)
- LMSYS 2nd, [Rist] pref: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527685)
- LMSYS 3rd, In The Arena: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527766)
- LMSYS 4th, CAST: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/529067)
- LMSYS 5th, Team Danube: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527669)
- LMSYS 9th, Ebi: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527704)
- LMSYS 13th, gpt2-chatbot-which-trusted-cv: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/540876)
- LMSYS 16th, Chris Deotte: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527596)
- LMSYS 18th, Shelton: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527595)
- LMSYS 19th, MRIC: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/528288), [part 2](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527651)
- WSDM 1st, whitefebruary: [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/569902)
- WSDM 2nd, zhudong1949: [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567948)
- WSDM 3rd, PLaMo 1000000B: [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567584)
- WSDM 4th, HKUST-GZ DSA KiMi Lab: [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/568522)
- WSDM 5th, Just doing: [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567856)
- WSDM 6th, Oh Your Mercy Never Fails: [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567600)
- WSDM 7th, Team Turing: [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567589)
- WSDM 12th, monsaraida: [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567614)
- Science Exam 1st, Team H2O LLM Studio: [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446422), [part 2](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446240)
- Science Exam 2nd, lytic: [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/448256)
- Science Exam 3rd, Podpall: [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446358)
- Science Exam 4th, Preferred Scantron: [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446307)
- Science Exam 5th, Preferred ChattyKids: [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446293)
- Science Exam 6th, RAG to riches: [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/447647)
- Science Exam 7th, days: [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/447155)
- Science Exam 10th, kami: [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446248)
- Science Exam 11th, ScienceGPT: [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446660)
- Science Exam 12th, kaggle is few shot learner: [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446301)
- Science Exam 13th, kurupical: [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446231)
- Science Exam 14th, Maxim Tsygankov: [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446484)
- Science Exam 15th, Life is full of surprise: [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446816)
- Science Exam 17th, Sadge: [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446242)
- Science Exam 18th, Chan Kha Vu: [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446261)
- Science Exam 19th, steubk: [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446395)
- Science Exam 20th, SkyFish Up Up: [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/448114)
- DAIGT 1st, Udbhav Bamba, Raja Biswas, Nicholas Broad: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/473295), [part 2](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470121)
- DAIGT 2nd, Guanshuo Xu: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470395)
- DAIGT 3rd, nlp team: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470333)
- DAIGT 4th, Ertugrul & Chase: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470179)
- DAIGT 5th, Linguistic Ninjas: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470093)
- DAIGT 6th, Davide Cozzolino: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471831)
- DAIGT 7th, Hao Mei: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470643)
- DAIGT 8th, Abdullah Meda: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470224)
- DAIGT 9th, LLMLab: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470255)
- DAIGT 12th, Uesugi Erii: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470396)
- DAIGT 13th, RB: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470593)
- DAIGT 14th, takaito: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470193)
- DAIGT 18th, ai galvatron: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470061)
- DAIGT 19th, Darek Kłeczek: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470181)
- PII 1st, Fold Zero: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497374)
- PII 2nd, dott: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497352)
- PII 3rd, Rai: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497482)
- PII 4th: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497367)
- PII 5th, R & T & M: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497306)
- PII 6th, Yusuke Nakayama: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498304)
- PII 7th, Mike & Wasjaip: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497310)
- PII 8th, Amed: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497323)
- PII 9th: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497177)
- PII 11th: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497184)
- PII 12th, GoGo: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498130)
- PII 13th, Yuki Okumura: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497371)
- PII 14th, M & Y & K: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497968)
- PII 18th, Dileep Jayamal: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497266)
- Eedi 1st, MTH 101: [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/mth-101-1st-place-detailed-solution)
- Eedi 2nd, CQYR: [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/cqyr-2nd-place-solution)
- Eedi 3rd, Waseda Pochi: [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/waseda-pochi-3rd-place-solution-with-magic-boost)
- Eedi 4th, takoi & charmq & kami: [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/takoi-charmq-kami-4th-place-solution)
- Eedi 5th, Ebi & ktr: [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/ebi-ktr-5th-place-solution)
- Eedi 6th, Nikita Babich: [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/nikita-babich-6th-place-solution)
- Eedi 7th, terekaerumasahmet: [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/terekaerumasahmet-private-7th-public-2nd-place-sol)
- Eedi 8th, Yannan Chen: [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/yannan-chen-8th-place-solution)
- Eedi 9th, Study Hard: [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/study-hard-private-9th-public-7th-place-solution)
- Eedi 10th, sayoulala: [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/sayoulala-10st-place-solution-summary)
- Eedi 11th, H&Y&L: [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/h-y-l-private-11th-public-9th-place-solution-summa)
- Eedi 12th, chizhu: [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/chizhu-12th-place-solution)
- Eedi 13th, qwenqwenqwenqwenqwenqwenqwenqw: [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/qwenqwenqwenqwenqwenqwenqwenqw-13th-place-solution)
- Eedi 14th, eeee: [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/eeee-rsi-14th-place-solution)
- Eedi 15th, iws: [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/iws-15th-place-solution)
- MAP 1st, tascj: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/1st-place-solution)
- MAP 2nd, looking for remote job: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/map2025-private-and-public-2nd)
- MAP 3rd, monsaraida & Masaya: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/3rd-place-solution)
- MAP 4th, THLUO: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/4th-place-solution-single-model-pb-0-948-lb-0-951)
- MAP 5th, Naoism: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/5th-place-solution)
- MAP 6th, Manan Jhaveri: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/mananjhaveri-map-6th-place-solution)
- MAP 7th, S T I T Y: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/private-7th-public-10th-place-solution)
- MAP 8th, Takashi Someya: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/8th-place-solution)
- MAP 9th, kanto-kaggler: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/9th-place-solution)
- MAP 10th, Liwen Zheng: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/10th-place-solution)
- MAP 12th, Eisuke Okuda: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/12th-place-solution)
- MAP 13th, iws: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/map-competition-13th-place-gold-medal-solution)
- MAP 15th, You've Already Won: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/15th-place-solution-writeup)
- MAP 18th, Chris Deotte: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/18th-place-pyramid-ensemble)
- Jigsaw 1st, Guanshuo Xu: [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613305)
- Jigsaw 2nd, ^^: [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/2nd-place-solution)
- Jigsaw 3rd, Sergio Manuel Papadakis: [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/3rd-place-solution)
- Jigsaw 4th, Dream Team: [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/4th-place-solution)
- Jigsaw 5th, Flash: [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613421)
- Jigsaw 6th, ducnh279: [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613150)
- Jigsaw 7th, ktr: [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/7th-place-solution)
- Jigsaw 8th, Reddit comment moderators: [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613195)
- Jigsaw 9th, lllleeeo + mango: [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/9th-place-solution)
- Jigsaw 11th, takaito/Muj!rush!/yukko/miyaki: [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613506)
- Jigsaw 12th, losingself: [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/12th-place-solution)
- Jigsaw 13th, ISE@JNU-1: [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/13th-place-solution-using-positive-examples-from)
- Jigsaw 15th, hasibirok0 / kfsky / Kinosuke: [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613611)
- Jigsaw 17th, Ebi: [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613071)
- Jigsaw 18th, YF: [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/18th-place-solution)
- Make Data Count 1st, Ali / Kea: [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/writeups/1st-place-solution)
- Make Data Count 2nd, Mohsin and Nikhil: [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/writeups/2nd-place-solution)
- Make Data Count 3rd, BRBR: [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/writeups/3rd-place-solution)
- Make Data Count 4th, [NVIDIA] Raja & Ahmet & David: [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/writeups/4th-place-solution)
- Make Data Count 5th, cm391: [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/writeups/5th-place-by-standing-on-the-shoulders-of-giants)
- Make Data Count 6th, Team: [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/writeups/6th-place-solution)
- Make Data Count 7th, 反卷局重新起航: [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/writeups/7th-place-solution)
- Make Data Count 8th, zhang2dog: [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/writeups/8th-place-solution)
- Make Data Count 9th, flash attention: [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/writeups/9th-place-solution)
- Make Data Count 10th, Khoi Nguyen: [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/writeups/tricks-10char)
- Make Data Count 11th, Have Hope: [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/writeups/11th-place-solution)
- Make Data Count 12th, choya & Okumura & takai: [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/writeups/12th-place-solution)
- Make Data Count 13th, RB, NB, BD: [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/writeups/13th-place-solution)
- Make Data Count 15th, idk: [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/writeups/shake-down-solution)
- Make Data Count 20th, Kawsar Hossain: [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/writeups/20th-place-solution-regex-qwen-deberta-for-mdc)

**Code**

- WSDM Cup 7th, Team Turing inference notebook: [wsdm-7th-place-solution](https://www.kaggle.com/code/conjuring92/wsdm-7th-place-solution)
- Make Data Count 4th, tool-calling agent that made the synthetic labels: [mdc-tool-calling-agent-demo](https://www.kaggle.com/code/conjuring92/mdc-tool-calling-agent-demo)

**Papers and other sources**

- Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (2021)
- Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (2023)
- Zhang et al., [Deep Mutual Learning](https://arxiv.org/abs/1706.00384) (2017)
