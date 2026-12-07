---
title: "LMSYS Chatbot Arena on Kaggle: how the top 20 taught a 9B model to judge like a human"
date: "2026-10-28"
publishDate: "2026-10-28"
description: "A synthesis of the top-20 LMSYS Human Preference Predictions solutions: why every winner ran Gemma-2-9B, how 1st place distilled 70B-class teachers into it, what reward pretraining and pseudo-labels bought, and how a data leak split the leaderboard across two test sets."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "reward-model", "preference-learning", "knowledge-distillation", "lora", "quantization", "pseudo-labeling", "gemma"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 27
---

> **TL;DR.** Winner: **sayoulala (team BlackPearl), solo, private log loss 0.96898.** Decisive lever: **model fit.** He trained Llama-3-70B and Qwen2-72B as teachers off Kaggle, distilled their predictions into Gemma-2-9B, averaged five fold adapters into one, and quantised it to 8 bits so it ran on two T4s in nine hours. The lesson: when the inference box is fixed, the competition is about how much of a big model's judgement you can pour into a small one. All ten published top-20 solutions ran Gemma-2-9B; what separated the top five was extra preference signal injected *before* the final fine-tune.

![The five-lever strip with Model fit lit as the decisive lever and Data half-lit for pseudo-labels and reward pretraining](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-1.webp)

The strip above is the frame this series puts on every Kaggle LLM competition: five places an edge can come from, with the decisive one lit. In LMSYS it was model fit, with data a close second. The one thing that did break, a data leak in the last week, moved the leaderboard more than any technique.

The competition ran from May to August 2024 and asked a question that sounds trivial: given a prompt and two chatbot answers, which one did the human prefer? It is the question a reward model answers inside RLHF. Yet across 1,849 teams, the winning private score was only about 0.13 better than guessing one third for everything. Human preference is noisy, and the top 20 fought over the last few hundredths of a nat.

This post synthesises every published solution writeup we could find. Scanning all 292 forum topics, the "All Rank Solution" index thread and the leaderboard's writeup links turned up **15 writeups, all covered here**: ten from the top 20 (ranks 1, 2, 3, 4, 5, 9, 13, 16, 18, 19) and five from further down (21, 22, 26, 156 and 235). Every top-10 writeup gets its own section with a figure; the rest get a paragraph or a sentence each, grouped by approach. The ten top-20 teams that published nothing are named in the scorecard and marked "no writeup"; we do not guess their methods.

## 1. The task in 60 seconds

![The notebook budget: two T4s, nine hours, internet off, 25,000 hidden test rows](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-17.webp)

Each row is one Chatbot Arena battle: a user types a prompt, two anonymous models answer, and the user votes A, B or tie. Kaggle gave **55k** training battles with columns `id, model_a, model_b, prompt, response_a, response_b` and three one-hot targets `winner_model_a`, `winner_model_b`, `winner_tie`. The text fields are JSON lists, because a battle can run for several turns. The model names appear in train only, so you cannot lean on "GPT-4 usually wins" at test time.

The hidden test set held about **25,000** rows. Your submission was a notebook that ran offline: internet off, at most **9 hours** of CPU or GPU time, with Kaggle's **2x T4** as the GPU. External data was allowed, so most training happened off Kaggle; the notebook only had to *run* the result. Prize money was USD 100,000.

![A battle row and its A/B-swapped twin with the label mirrored](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-3.webp)

The row above is a made-up example in the dataset's shape, not a real row. Notice the right panel. If you swap the two responses and swap the label, you get a new training example that encodes exactly the same human judgement. That symmetry is the single idea every published top-20 solution used, and it shows up three ways: as data augmentation, as a second model trained on swapped inputs, and as test-time augmentation (predict both orders, un-swap, average).

## 2. The metric, with a worked toy score

Scoring was multiclass log loss over the three columns, lower is better:

$$
\text{LogLoss} = -\frac{1}{N}\sum_{i=1}^{N}\sum_{c \in \{A,B,\text{tie}\}} y_{i,c}\,\ln p_{i,c}
$$

where $N$ is the number of test rows, $y_{i,c}$ is 1 for the class the human chose and 0 otherwise, and $p_{i,c}$ is your predicted probability for class $c$. Since only one $y_{i,c}$ is 1, each row contributes $-\ln p$ of the class that actually happened.

![Per-row log loss for confident hits, a uniform guess and confident misses](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-4.webp)

Work it on five rows. A confident hit at $p=0.88$ costs $-\ln 0.88 = 0.128$. A decent hit at $p=0.60$ costs ${0.511}$. A uniform guess, one third for each class, costs $\ln 3 = 1.099$ no matter what the human did. A confident miss, where you gave the true class only ${0.05}$, costs ${2.996}$, and at ${0.04}$ it costs ${3.219}$. Measured against the uniform guess, each confident hit saves ${1.099 - 0.128 = 0.971}$ and each confident miss at ${0.05}$ loses ${2.996 - 1.099 = 1.897}$. One miss erases almost two hits, and the asymmetry only grows as $p$ shrinks.

The chart's reference lines frame the whole competition. Uniform guessing scores ${1.0986}$; first place scored ${0.96898}$ on the private set, a gap of ${0.1296}$. That is what label noise looks like. Valentin Werner's forum thread made the point early: the same pair of answers draws different votes from different humans, so the log-loss floor is high.

Two consequences follow. **Never predict a hard 0 or 1**: CAST (4th) gave the non-empty side of an empty-response battle only 0.88, citing this sensitivity plus label noise. And **calibrate**: the 13th-place solution tuned a temperature on validation and renormalised predictions to the training class priors.

![Post-processing rules drawn as probability bars](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-14.webp)

Every published post-processing rule does one thing: pull the model back from certainty where it has no business being sure. CAST hard-codes two cases the model cannot see well, an empty response and two identical responses. The 13th-place solution nudges the other side up by a factor of 1.05 when one answer contains refusal phrases such as "sorry" or "as an AI", then renormalises. The 22nd-place team found that rows longer than the maximum length scored about 1.00 log loss against 0.900 overall, because the model never saw the end of the answers, so they replaced those predictions with near-uniform probabilities leaning slightly toward the longer response. They also multiplied the logits by a temperature between 0.85 and 0.95, which bought 0.001 to 0.002.

## 3. What made it hard

Three constraints decided the shape of every solution.

**The judgement needs a big model; the box only fits a small one.** Two T4s, with no FlashAttention 2 kernels for their sm75 architecture, had to push 25,000 long multi-turn battles through the model in under nine hours. A 70B model does not fit that budget; a 9B one does, if quantised and batched carefully. Every top solution answers "how do we get 70B quality out of a 9B forward pass?"

**Conversations are long.** Prompts and responses can each run thousands of tokens over several turns. The top teams trained at 1,024 to about 4,340 tokens and inferred at up to 4k or 8k. What you cut matters, and the writeups disagree on where to cut.

**The leaderboard broke a week before the end.** On 4 to 5 August 2024 Yurnero's team proved it by probing: a uniform submission scores 1.098, the same one with leak-altered rows 1.030. Host Lisa Dunlap traced it: a public leaderboard-analysis notebook published by LMSYS contained past battles' metadata and human labels (no chat text), including battles that were in Kaggle's train and test sets, matchable through fields such as token counts. Kaggle kept the deadline, replaced the private test set with unpublished battles and re-ran every selected submission. The public number-one, "Leak User", scored **0.29588** on public and finished **174th** on private.

![Public versus private rank for the top 20; Leak User falls from 1 to 174](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-5.webp)

The chart above needs one warning before you read it, and it applies to every public number in this post. **Public scores (about 0.83 to 0.88) were computed on the original, leak-affected public split. Private scores (0.969 to 0.986) were computed on the replacement set, which is a different and harder set of battles.** So "public 104 to private 18" is not an overfitting shake-up; it compares ranks on two different tests. Among no-leak teams, ranks were stable: the eventual top three sat at public 6, 5 and 8.

## 4. The top-20 scorecard

Private scores are on the replacement test set; public ranks are on the original set. 1,688 teams appear on the final board; gold went to the top 13.

| Rank | Team | Private | Public rank | Key idea | Source |
|---|---|---|---|---|---|
| 1 | BlackPearl (no leak), sayoulala | 0.96898 | 6 | Distil 70B-class teachers into Gemma-2-9B | [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527629) |
| 2 | [Rist] pref (no leak) | 0.97425 | 5 | Full fine-tuning, full swap, 240k pseudo-labels | [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527685) |
| 3 | In The Arena (no leak) | 0.97770 | 8 | Reward-model starts, 500k+ generated pairs | [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527766) |
| 4 | CAST (no leak) | 0.98031 | 15 | Per-turn truncation budget, rules | [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/529067) |
| 5 | Team Danube | 0.98129 | 14 | Reward pretraining on UltraFeedback | [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527669) |
| 6 | whak (no leak) | 0.98156 | 23 | unknown | no writeup |
| 7 | Qlora is all we need | 0.98162 | 34 | unknown | no writeup |
| 8 | Safari | 0.98274 | 61 | unknown | no writeup |
| 9 | Ebi (no leak) | 0.98280 | 21 | Swapped-data twin, length-gated reward model | [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527704) |
| 10 | Ilya Novoselskiy | 0.98310 | 86 | unknown | no writeup |
| 11 | LLMT | 0.98353 | 65 | unknown | no writeup |
| 12 | tq (no leak) | 0.98379 | 22 | unknown | no writeup |
| 13 | gpt2-chatbot-which-trusted-cv | 0.98392 | 57 | Three-stage preference transfer | [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/540876) |
| 14 | NHA | 0.98392 | 9 | unknown | no writeup |
| 15 | M (no leak) | 0.98427 | 58 | unknown | no writeup |
| 16 | Chris Deotte (no leak) | 0.98532 | 18 | Measured public-notebook ladder | [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527596) |
| 17 | less is more (no leak) | 0.98541 | 29 | unknown | no writeup |
| 18 | Shelton (no leak) | 0.98551 | 104 | Public notebook, unfrozen, more data | [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527595) |
| 19 | MRIC (no leak) | 0.98564 | 28 | Public notebook, more LoRA targets | [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/528288) |
| 20 | luckydog (no leak) | 0.98585 | 16 | unknown | no writeup |

Ranks 13 and 14 show the same displayed score; the API orders them 13 then 14. The whole top 20 spans only 0.01687 of log loss. The gap from 1st to 2nd (0.00527) is larger than the gap from 5th to 20th (0.00456): the winner had something the others did not.

## 5. The top-20 landscape

![Technique matrix: top-20 ranks by technique, no-writeup ranks shaded](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-6.webp)

Read the matrix row by row. Two rows are solid across every writeup: **10 of 10** ran Gemma-2-9B in the final submission and **10 of 10** used A/B swapping. CAST (4th) tested Llama-3-8B and Llama-3.1-8B against `gemma-2-9b-it` and found Gemma "much better" than both.

**Table stakes**, shared by nearly everyone: Gemma-2-9B with LoRA on all or most linear layers at rank 32 or above; one epoch of fine-tuning; the extra "33k" Arena set that Abdullah Meda posted (about 21k rows after deduplication, used by **8 of 10**, the other two not stating); A/B symmetry; length-sorted batched inference split across the two T4s.

**What separated the top five from 6 to 20** was *preference signal injected before the competition fine-tune*. Ranks 1, 2, 3 and 5 all had at least one of: a larger teacher's logits (1st), hundreds of thousands of pseudo-labelled pairs (2nd and 3rd), or a reward-model starting point or reward-pretraining stage (1st, 2nd via ArmoRM, 3rd, 5th). That row reads **6 of 10**, and all six sit in the gold zone (ranks 1 to 13). The writeups from ranks 16, 18 and 19 are upgrades of public notebooks with none of this.

The writeups contradict each other on almost every second-tier technique:

| Technique | Worked for | Did not work for |
|---|---|---|
| Pseudo-labelling | 2nd, 3rd (decisive), 9th, 4th | 13th; 5th placed without it |
| Distillation from bigger models | 1st (the winning idea) | 3rd, 13th, 19th could not make it work |
| UltraFeedback | 1st, 5th as pretraining; 4th as pseudo-labels | 3rd (no better than ORPO-DPO mix); 17th member found it hurt as direct training data |
| Label smoothing | 3rd (0.03) | 13th |
| Weight / LoRA averaging | 1st averaged 5 fold LoRAs | 13th: LoRA averaging, SWA and EMA all failed |
| Model-identity auxiliary heads | 16th (0.891 to 0.890) | 3rd, 13th |
| 8-bit speed-ups | 1st (GPTQ), 5th, 9th, 16th (bitsandbytes) | 13th found little speed gain for classification |

A plausible reconciliation for UltraFeedback, stated by no single team: it helps as a warm-up stage and hurts inside the final fine-tune, because its prompts come from evaluation sets rather than Arena users, the provenance problem justin1357 (17th) pointed at.

## 6. The winning solution: "Distill is all you need"

![BlackPearl: two 70B-class teachers distilled into a 9B student, five LoRAs averaged, 8-bit on two T4s](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-18.webp)

sayoulala's insight: you cannot run 70B in the notebook, but you can run it *on the training set*, off Kaggle, and teach a 9B model to reproduce its full probability distribution, not just the hard human label. The teacher's probabilities carry information the one-hot label throws away: "this was a near tie, B slightly better" is a far richer target than "B". If you want the general mechanism, our posts on [knowledge distillation fundamentals](/blog/machine-learning/edge-ai/knowledge-distillation-fundamentals) and [distillation in LLMs](/blog/machine-learning/large-language-model/distillation-in-llm) build it from scratch. Here is the pipeline step by step, from his writeup.

**Data.** Kaggle train, the 33k Arena rows, and "ut" data: UltraFeedback converted to competition format, the 157k set Darek Kleczek shared in the forum. Note UltraFeedback's labels come from GPT-4 as a judge, not humans.

**Backbones.** Llama-3-70B, Qwen2-72B and Gemma-2-9B, each as `AutoModelForSequenceClassification` with a 3-way head. LoRA for the 9B and QLoRA for the 70B and 72B; all linear layers; **r=64, alpha=128**; max length 1,024; 2 epochs; global batch 64.

**Step 1, post-pretrain.** One epoch on UltraFeedback for all three models at lr 1e-5: a reward-pretraining stage before any Arena data.

**Step 2, teacher logits.** Five folds: train on four fifths of Kaggle plus the 33k, hold out one fifth. Do this for both 70B-class teachers, then infer the class distribution on the training rows.

**Step 3, distil.** Fine-tune Gemma-2-9B on the teachers' logits with a distillation loss at lr 5e-5. The writeup says "at least three loss for training" without spelling out every term.

**Step 4, merge.** Average the LoRA layers of the five fold students into one adapter. One forward pass at test time instead of five.

**Step 5, quantise.** GPTQ 8-bit, then test-time augmentation at length 2,000 in the submission. Our [GPTQ and AWQ post](/blog/machine-learning/edge-ai/llm-quantization-weight-only-gptq-awq) covers why 8-bit weight-only quantisation of a 9B model costs almost nothing in accuracy.

The cross-validation numbers are the proof that the idea works. Per fold, Qwen2-72B scored 0.875, 0.881, 0.869, 0.880, 0.875 (mean 0.876); Llama-3-70B scored 0.874, 0.877, 0.877, 0.873, 0.873 (mean 0.8748); the distilled Gemma-9B scored 0.862, 0.876, 0.858, 0.872, 0.868 (mean 0.8672). **The student beat both teachers in four of five folds and on average.** Soft targets from two different teachers regularise the student, which ends up acting like an ensemble of both. Public LB was 0.882 (0.876 with TTA), private 0.96898, and he called CV and LB "very consistent". A secondary source (Nebius's competition review) says training used 8x A100 80GB; the Kaggle post does not state it, so treat that as unverified.

Below is an illustrative toy of the distillation objective and the swap TTA. It is our sketch of the idea, not BlackPearl's code (his repository is linked in Sources). Because the writeup does not list the exact loss terms, the mix here, hard-label cross-entropy plus a KL term to each teacher, is an assumption.

```python
# Illustrative toy, NOT the team's code: 3-way preference distillation + swap TTA.
import torch
import torch.nn.functional as F

def distill_loss(student_logits, teacher_probs_list, hard_labels, alpha=0.5, T=1.0):
    """student_logits: [B, 3] for (A wins, B wins, tie).
    teacher_probs_list: list of [B, 3] class distributions from the 70B-class teachers.
    hard_labels: [B] int64 in {0, 1, 2}."""
    ce = F.cross_entropy(student_logits, hard_labels)
    log_p = F.log_softmax(student_logits / T, dim=-1)
    kl = sum(
        F.kl_div(log_p, t.clamp_min(1e-6), reduction="batchmean") * T * T
        for t in teacher_probs_list
    ) / len(teacher_probs_list)
    return alpha * ce + (1 - alpha) * kl

SWAP = torch.tensor([1, 0, 2])  # A-wins <-> B-wins, tie stays tie

@torch.no_grad()
def predict_with_swap_tta(model, batch_ab, batch_ba):
    """batch_ab: inputs in (prompt, A, B) order; batch_ba: same rows with A and B swapped."""
    p_ab = model(**batch_ab).logits.softmax(-1)
    p_ba = model(**batch_ba).logits.softmax(-1)[:, SWAP]  # un-swap the columns
    return 0.5 * (p_ab + p_ba)

# Five fold students -> one adapter: average matching LoRA tensors.
def average_lora_state_dicts(state_dicts):
    keys = state_dicts[0].keys()
    return {k: torch.stack([sd[k].float() for sd in state_dicts]).mean(0) for k in keys}
```

A caution on the last function: averaging LoRA A and B matrices separately is not the same as averaging the low-rank products $BA$, so it only works when the folds start from the same initialisation and stay close. It evidently worked for BlackPearl; the 13th-place team reports LoRA averaging did *not* work for them.

## 7. Ranks 2 to 9 in depth

Five more top-10 teams published. Each bet on a different way to get more preference signal into a 9B model than 55k noisy votes contain.

### 2nd: [Rist] pref, full fine-tuning and a kernel rewrite

![Full swap puts each battle and its mirrored twin in one optimizer step](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-9.webp)

**What they did.** tascj, sakaku and kapenon took the opposite road on model fit: **no LoRA at all**. They trained every parameter in BF16, using an optimizer with **Kahan summation** to keep BF16 updates accurate, which let a 7B model train on one A100 80G and the 9B on two. The last ten days ran on 4x A100 80G.

Their best single trick is "**full swap**": put each sample *and* its A/B-swapped twin into the same optimizer step, accumulating both gradients. Against random swapping it gave a stable **-0.003** log loss on Gemma-2-9B. Adding prompt-A-B and prompt-A-prompt-B input formats the same way gave another -0.001. They used the MT-Bench judge instructions as the template and a re-initialised two-layer head, because the default head init produced a high early loss.

**How it was built.** Stage 1 fine-tuned Gemma-2-9B (val 0.891), Gemma-2-27B (0.883) and the reward model `ArmoRM-Llama3-8B` (0.899), averaging 0.876. Stage 2 pseudo-labelled **240k** rows (110k from lmsys-chat-1m, 130k external rows screened with a 1.5B model) with that ensemble and retrained Gemma-2-9B and ArmoRM; stage 3 continued on the 55k plus 21k. The two final models validated at 0.884 and 0.890, ensembled 2:1 to 0.876 or 0.877, and scored 0.868 on the old public board.

**Why it worked here.** Full swap removes position bias inside every gradient, not on average over an epoch: the model never gets a step in which "A" leans one way without its mirror pulling back. The stage-1 ensemble, 27B included, is effectively a distillation teacher: 2nd reached for the same idea as 1st through labels rather than logits.

**What inference cost.** On inference, they split layers across the two T4s and pipelined them, concatenated sequences with `cu_seqlens` so there was no padding anywhere, and ported Triton kernels from lightllm and lmdeploy for softcapped attention, RMSNorm and rotary embeddings. That is how a 9B plus an 8B fit in nine hours with no 8-bit quantisation in the writeup.

### 3rd: In The Arena, reward models and half a million new battles

![Data factory: Arena prompts, open-LLM responses, ensemble soft labels, 500k+ pairs](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-10.webp)

Raja Biswas and Mark Tenenholtz had two ideas. **First, start from reward models, not chat models.** They swapped `gemma-2-9b-it` for `sfairXC/FsfairX-Gemma2-RM-v0.1` and Llama-3.1-8B-Instruct for `RLHFlow/pair-preference-model-LLaMA3-8B`. The Gemma reward model alone reached about 0.895 on LB. Our post on [reward modeling from human preferences](/blog/machine-learning/reinforcement-learning/reward-modeling-from-human-preferences) explains what those checkpoints already know.

**Second, manufacture data.** They took prompts from lmsys-chat-1m, generated responses with a variety of open LLMs through vLLM (temperature 0.7, top_p 0.9), batching by number of turns rather than length for throughput, and soft-labelled the resulting **500k+** pairs with a baseline ensemble. Gemma2-RM trained with these pseudo-labels reached 0.880 without TTA at 8k length. A second round of pseudo-labelling added little, and UltraFeedback was no better than the ORPO-DPO mix.

**Why it worked here.** The Kaggle train set is small and noisy, and the test battles come from the same Arena traffic as lmsys-chat-1m. Generating fresh responses to real Arena prompts and labelling them with an ensemble gives the student hundreds of thousands of in-distribution examples whose soft labels are less noisy than one human vote.

**How it was built.** Mark used QLoRA r=64, alpha=16 on all linear layers, batch 16, sequence length 1,800; plain-text tags such as `<RESPONSE A>` were not added to the vocabulary, because training new embeddings hurt; **disabling Gemma-2's logit softcapping** improved CV and LB by about 0.002; A/B flip TTA was worth about 0.007. Raja used **label smoothing 0.03**, removed about 300 high-loss rows, and kept the first two and last two turns of long chats. The final was two Gemma-2-9B checkpoints at 4,096 and 3,072 tokens.

Their candid failures matter as much: they could not train Gemma-2-27B well, and they were "totally convinced" distillation was the key "but we couldn't get it right". First place proved them right.

### 4th: CAST, the careful truncator

![CAST's 2,048-token budget with the overflowing round split 20/40/40](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-11.webp)

**What they did.** CAST kept the model simple and spent its effort on what goes into the context. The backbone was `gemma-2-9b-it` with `Gemma2ForSequenceClassification` and LoRA in bf16 (r=64, alpha=16, dropout 0.05), chosen empirically: it "performed much better than both Llama3 8b and Llama3.1 8b".

**How it was built.** Data was the official 55k plus the deduplicated 33k; they made 20 folds but trained on one. Stage 2 added pseudo-labels for 30k UltraFeedback rows, taking the set above 100k rows, and retrained from scratch. The input used a "Round k" template. When the last round overflows the 2,048-token training budget, the remaining tokens split **20% prompt, 40% response A, 40% response B**, each cut marked with an ellipsis, and the round is dropped entirely if fewer than 80 tokens remain. Inference raised the length to 3,072 and averaged the original and swapped passes. Training ran on 4x A100 40G.

**Why it worked here.** Naive right-truncation of a multi-turn battle chops the end of response B, so the model is asked to judge one complete answer against one half answer. A per-field budget keeps both answers visible in equal measure, which is exactly the comparison the human made. The empty and identical-response rules in section 2 cover the degenerate rest.

**What it bought.** Fourth place and USD 20,000 with a single LoRA model plus TTA, no teacher, no reward-model start. It is the only top-five team without reward pretraining.

### 5th: Team Danube, reward pretraining and nothing else

![Danube: UltraFeedback win/loss pretraining before fine-tuning, up to 0.020](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-12.webp)

**What they did.** Psi, dott and Pascal Pfeiffer used no pseudo-labels, no distillation and no lmsys-chat-1m. They had fine-tuned top RewardBench models and noticed that RLHFlow's reward models beat the base and instruct versions of the same backbone, so they reproduced the recipe: **pre-train Gemma-2-9B on all of UltraFeedback with binary win/loss**, then fine-tune on the competition data.

**How it was built.** Everything ran in H2O LLM Studio. A single fold reached about 0.880. The final was the same configuration trained twice on full data, one run on swapped A/B order and inferred on swapped input, blended to about 0.873 on the old public board. Inference ran INT8 on both T4s at 4k context, "to be safe for the re-run".

**Why it worked here.** A win/loss pretraining stage teaches the backbone the *shape* of the task, compare two answers and output a preference, before it meets the noisy three-class Arena labels.

**What it bought.** "Up to 20 points", 0.020 log loss, on CV and public LB, larger than any other single change any team reported. Fifth without pseudo-labels is the top 20's best evidence that reward pretraining alone carries most of what pseudo-labels gave others.

### 9th: Ebi, a second model instead of TTA, and a length gate

![Ebi's length gate: Llama-3 runs only on the short and long tails](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-13.webp)

**What he did.** Ebi, solo, built three models. Two were `gemma-2-9b-it` with LoRA on all linear layers (r=32, alpha=64, one epoch, lr 8e-5, global batch 16), one trained on the original order and one on swapped data, ensembled instead of running swap TTA. The third was Llama-3-8B initialised from **RLHFlow's pair-preference model**, a reward model that already takes two responses (r=128, alpha=128, lr 5e-5).

**Data and input.** Kaggle train plus the 33k set, plus about **45k pseudo-labelled rows** from lmsys-chat-1m: English, non-redacted conversations, unique prompts, and two responses from different models per prompt, deliberately only two so the volume covered as many prompts as possible. Only the last responses were tagged A and B; earlier turns went into a context block, truncated from the left.

**The length gate.** Three models did not fit in nine hours, so **Llama-3 ran only on rows of at most 512 or at least 1,500 tokens**. Inference used merged 8-bit weights and length-based batch sizes.

**What it bought.** The ladder is the clearest A/B test in the competition. One Gemma with swap TTA scored 0.890 on the old public board; a second Gemma trained on swapped data took it to 0.887; adding the chat-1m pseudo-labels to both gave 0.881 (private 0.9859); adding the gated Llama-3 left public unchanged at 0.881 yet improved private to **0.9828**. The reward-model member added diversity the old public set did not reward and the replacement set did.

### The no-writeup ranks inside the top 10

Ranks 6 (whak), 7 (Qlora is all we need), 8 (Safari) and 10 (Ilya Novoselskiy) published nothing that the forum, the index thread or the API lists. Ilya Novoselskiy's climb from public 86 to private 10 is the largest inside the top ten, and unexplained.

## 8. Ranks 11 to 235, grouped by approach

### Staged preference pretraining (13)

![13th place: three stages, each closer to the task](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-15.webp)

**13th, gpt2-chatbot-which-trusted-cv.** heartkilla, solo gold, ran three-stage transfer, each stage closer to the final task. Stage 1, task adaptation: full fine-tuning on about 700k binary pairs from RLHFlow's preference collection, excluding SHP and PKU. Stage 2, domain adaptation: about 900k pairs from Nectar's lmsys-chat-1m subset, ranked by GPT-4. Stage 3: 4-bit QLoRA as a three-class model on competition data plus the 33k, toxic-dpo (to remove leftover refusal behaviour) and HelpSteer2 (tie when helpfulness differs by less than 1). Finals were Llama-3.1-8B and Gemma-2-9B. Prompting was worth about 0.01 in total: left truncation, turn alternation (prompt 1, a 1, b 1, prompt 2, ...) instead of all of A then all of B, and an instruction appended at the end. Training used 0.7 cross-entropy plus 0.3 focal loss, and rsLoRA gave about 0.02 from the start. That 1.6M pretraining pairs still landed 13th suggests distribution (GPT-4 rankings, not Arena humans) mattered more than size.

### Public-notebook upgrades (16, 18, 19)

![Chris Deotte's ladder from 0.941 to 0.885](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-16.webp)

**16th, Chris Deotte.** The competition's most-voted post is a reproducible ladder from a public QLoRA notebook at 0.941 to 0.885, every step measured on the old public board. Read the deltas: the first three changes are worth 0.038 together, the next six only 0.013, and then truncating from the left, keeping the end of the conversation where the final answers live, is worth 0.005 on its own. His LoRA method: sweep alpha at r=16, then sweep r with alpha fixed. He measured that the best alpha moves with learning rate (alpha 4 at lr 2e-4, 64 at 6e-5, 192 at 2e-5), and trained in fp16 LoRA with 8-bit inference, about 10% faster than 4-bit QLoRA, which bought the longer inference length. Our [LoRA debugging post](/blog/machine-learning/debugging-training/debugging-lora-and-peft) covers why alpha and r interact this way.

**18th, Shelton.** Ray changed only the config of emiz6413's public Gemma-2 QLoRA notebook: all layers unfrozen (the public one froze the first 16), r=64 and alpha=32, lr 1e-5, extra external data the post does not name, and swap TTA at 2,100 tokens. A public notebook plus a few config changes reached rank 18.

**19th, MRIC.** Same public base, plus `o_proj` and `gate_proj` as LoRA targets (CV 0.921 to 0.908), 3,072-token training, no frozen layers, the deduplicated 21k, r=64 and a deeper custom head. They could not get two-stage fine-tuning to converge, distillation to work, or full fine-tuning to reach good CV.

### Below the top 20: five more writeups

Five teams outside the top 20 published, and several tested ideas no top-20 writeup tried. They are grouped by approach.

**Public-notebook upgrades (26, 156).** The 26th-place team (Qiwen Shi with three teammates) also started from emiz6413's 4-bit Gemma-2 notebook and reached 0.98728 private. They prefixed every turn with its number ("prompt 1", "response 1"), replaced the fixed truncation split with a *dynamic* one that gives prompt, A and B tokens in proportion to their original lengths, and switched from `adamw_8bit` to `adamw_hf`. Their most useful finding: concatenating the 21k extra rows with the train set did nothing, but *sequential* training, first on the extra data at lr 1e-4 and then on the original data at 1.5e-5, helped. LoRA was r=128 with alpha equal to rank, on q, k, v, o and gate projections. The 156th-place solution (Takamichi Toda) added the 33k set to the same public base, filtered out prompts under three words and pairs with identical text but conflicting labels, and averaged the LoRA weights of epochs 1 and 2; a DeBERTa approach and a generation-head variant both lost to the classification head.

**Feature-augmented input and soft-label self-distillation (21).** Valentin Werner's team ensembled two Gemma-2-9b-it models at 4,096 tokens. One model received a dozen rounded text statistics (length, sentence and paragraph counts, repetition and punctuation density) written into its input string; rounding mattered because every digit is a token. That model scored about 0.901 public and was better on ties, worse on winners, which is why it was kept for the ensemble. Their biggest gain came from relabelling: out-of-fold models predicted each fold, and training used **0.5 × human label + 0.5 × soft label**, which improved both score and calibration. Their diagnosis of the gap to gold: 20-hour experiment cycles.

**A better-aligned backbone and post-processing (22).** Ray777's team chose `princeton-nlp/gemma-2-9b-it-SimPO` because it beat plain `gemma-2-9b-it` (0.902 versus 0.908) on the hypothesis that a better-aligned model judges answers better; justin1357 (17th) had found SimPO-tuned Gemma-2 variants did poorly, a reminder that backbone results in this competition were noisy. The 33k set and A/B swap augmentation helped; the 55k set, relabelling it with their own models, and label smoothing did not. Their post-processing, temperature and the over-length rule, is in the section-2 figure. They note that an unselected model built on their own reward-model regularisation work, [arXiv 2406.10216](https://arxiv.org/abs/2406.10216), turned out to be their best on private.

**Generative judge, a cautionary tale (235).** SeshuRaju built a balanced 80,000-conversation set and fine-tuned Llama-3.1 and Gemma in *chat mode* with an LMSYS-style judge prompt at 3,072 tokens. The models collapsed to predicting one label for every row. It matches 156th's finding that the classification head wins.

### The no-writeup ranks 11 to 20

Ranks 11 (LLMT), 12 (tq), 14 (NHA), 15 (M), 17 (less is more) and 20 (luckydog) published no solution that the forum, the index thread or the API lists; a team name is not evidence of method.

## 9. What the forum taught everyone

| Thread | Takeaway |
|---|---|
| Darek Kleczek, "157k human preference ratings" | UltraFeedback in competition format; pretraining for 1st and 5th, pseudo-labels for 4th |
| Abdullah Meda, "Additional 21k labelled conversations" | The 33k Arena set nearly every top team used |
| Yixiao Yuan, "The magic behind Gemma2" | Gemma-2-9B became the default backbone |
| Marilia Prata and takaito on Bradley-Terry / Elo | Model identity predicts wins, but names exist in train only |
| Yurnero; Lisa Dunlap (host) | Leak found by probing, then root cause and replacement set |

The decisive external data, the default backbone and the leak all arrived through forum posts; justin1357 (17th) posted the thread that surfaced the leaked source.

## 10. What did not work

Aggregated across the ten top-20 writeups, with who reported it:

| Idea | Reported by |
|---|---|
| Gemma-2-27B (could not train well, or distil from) | 3rd, 13th |
| Distillation from a larger model | 3rd, 13th, 19th (13th: "should have tried distilling from an ensemble") |
| Llama-3.1-8B as backbone (worse than Llama-3 or Gemma-2) | 3rd, 4th, 17th member, 19th |
| Auxiliary model-identity loss | 3rd, 13th |
| Training new tag-token embeddings | 3rd |
| DoRA, LoftQ, LoRA+ (no clear gain) | 3rd, 13th |
| Label smoothing; Lion and Sophia optimizers; max/GRU pooling | 13th |
| Freezing layers | 13th; 16th, 18th and 19th all unfroze the public notebook's 16 |
| TF-IDF + LightGBM or DeBERTa blends | 13th, 17th member |
| Arena-Hard and MT-Bench as extra data | 13th |
| UltraFeedback as direct training data | 17th member |
| Llama-3.1-405B as judge or generator of synthetic data | 16th (labelling variant reached about 0.95 locally, did not help) |
| Two-stage fine-tuning; full-parameter FT | 19th |
| Treating LLM-classified subjective prompts as 1/3 | 19th (Eltayeb, using Qwen2-72B as classifier) |
| Long-to-short length-ordered training; expanding multi-turn chats into cumulative samples | 19th (Eltayeb) |
| A second pseudo-labelling round | 3rd |

Eltayeb's number: setting every row whose out-of-fold loss was worse than uniform to one third would give CV 0.717, yet a 72B classifier could not spot those rows in advance.

## 11. Lessons that transfer

1. **Distil big into small when inference is capped.** Train the large model where compute is cheap, transfer its full distribution, and ship the small one. The student can beat its teachers (1st, CV 0.8672 versus 0.8748 and 0.876).
2. **Start from the closest pretrained task.** Reward models or a reward-pretraining stage beat chat starts by large margins: about 0.020 for Danube, and the Gemma reward model alone at about 0.895 for 3rd. Six of ten writeups did this.
3. **Symmetry is free data.** Swap A and B in training (in the same step, for -0.003) and at inference (about 0.007 for 3rd). Ten of ten used it.
4. **Pseudo-label at scale, from the right distribution.** 240k to 500k self-generated pairs drove 2nd and 3rd; 1.6M pairs of GPT-4-ranked data still finished 13th. Arena-like prompts mattered more than volume.
5. **Decide what to throw away.** Keep the end of the conversation (16th: 0.005), or budget tokens per field (4th). Five of ten writeups say so explicitly.
6. **Trust CV when the board is compromised.** The 13th team put the lesson in its name: "which trusted CV".

The next competition in this track, the [WSDM Cup multilingual arena](/blog/machine-learning/learn-from-kaggle/kaggle-wsdm-cup-multilingual-arena-solutions), reran the question with a binary, multilingual target; its winners built directly on the LMSYS 1st and 2nd place recipes, and both sayoulala and Raja Biswas came back. Background: [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work).

## 12. References

**Competition**

- [LMSYS Chatbot Arena Human Preference Predictions competition page](https://www.kaggle.com/competitions/lmsys-chatbot-arena)

**Writeups by rank**

- 1st, BlackPearl: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527629)
- 2nd, [Rist] pref: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527685)
- 3rd, In The Arena: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527766)
- 4th, CAST: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/529067)
- 5th, Team Danube: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527669)
- 9th, Ebi: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527704)
- 13th, gpt2-chatbot-which-trusted-cv: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/540876)
- 16th, Chris Deotte: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527596)
- 18th, Shelton: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527595)
- 19th, MRIC: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/528288), [failed experiments](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527651)
- 21st, Valentin Werner and team: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527627)
- 22nd, Ray777 and team: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527673)
- 26th, Qiwen Shi and team: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527591)
- 156th, Takamichi Toda: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527938)
- 235th, SeshuRaju: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/524413)
- [All Rank Solution index thread](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527865)
- 17th member's threads: [discussion 523527](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/523527)
- Leak threads: [524079](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/524079), [524374](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/524374), [524356](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/524356)
- [External data thread](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/499756)
- [whak's request](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/524181)

**Code**

- 1st, BlackPearl: [GitHub repo](https://github.com/shyoulala/LMSYS_BlackPearl)
- 2nd, [Rist] pref: [GitHub repo](https://github.com/tascj/kaggle-lmsys-chatbot-arena)
- 3rd, In The Arena: [GitHub repo (mtenenholtz)](https://github.com/mtenenholtz/lmsys-chatbot-arena-solution), [GitHub repo (rbiswasfc)](https://github.com/rbiswasfc/lmsys-arena)
- 5th, Team Danube: [inference notebook](https://www.kaggle.com/code/philippsinger/cool-crab-v44-rev-ff-sub/)
- 16th, Chris Deotte: [training notebook 1 of 3](https://www.kaggle.com/code/cdeotte/16th-place-train-1-of-3)
- 18th, Shelton: [inference notebook](https://www.kaggle.com/code/faykudbq/18th-inference-gemma2-max-length-2100-tta)
- 26th: [training notebook](https://www.kaggle.com/code/tianhao0814/26th-training-gemma-2-9b-4-bit-qlora-fine-tuning), [inference notebook](https://www.kaggle.com/code/tianhao0814/26th-inference-gemma-2-9b-2-model-tta)
- Public base used by 18th, 19th, 26th and 156th: [emiz6413 Gemma-2 9B 4-bit QLoRA training notebook](https://www.kaggle.com/code/emiz6413/training-gemma-2-9b-4-bit-qlora-fine-tuning)
- 19th, MRIC: [weights on Hugging Face](https://huggingface.co/RoschildRui/LMSYS_Gemma2_QLoRA_ft)

**Papers and other sources**

- 22nd's reward-model regularisation paper: [arXiv 2406.10216](https://arxiv.org/abs/2406.10216)
- Secondary (unverified hardware claim): [Nebius competition review](https://nebius.com/blog/posts/chatbot-arena-competition-review)
