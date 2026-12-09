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
readTime: 53
---

> **TL;DR.** Winner: **sayoulala (team BlackPearl), solo, private log loss 0.96898.** Decisive lever: **model fit.** He trained Llama-3-70B and Qwen2-72B as teachers off Kaggle, distilled their predictions into Gemma-2-9B, averaged five fold adapters into one, and quantised it to 8 bits so it ran on two T4s in nine hours. The lesson: when the inference box is fixed, the competition is about how much of a big model's judgement you can pour into a small one. All ten published top-20 solutions ran Gemma-2-9B; what separated the top five was extra preference signal injected *before* the final fine-tune.

![The five-lever strip with Model fit lit as the decisive lever and Data half-lit for pseudo-labels and reward pretraining](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-1.webp)

The strip above is the frame this series puts on every Kaggle LLM competition: five places an edge can come from, with the decisive one lit. In LMSYS it was model fit, with data a close second. The one thing that did break, a data leak in the last week, moved the leaderboard more than any technique.

The competition ran from May to August 2024 and asked a question that sounds trivial: given a prompt and two chatbot answers, which one did the human prefer? It is the question a reward model answers inside RLHF. Yet across 1,849 teams, the winning private score was only about 0.13 better than guessing one third for everything. Human preference is noisy, and the top 20 fought over the last few hundredths of a nat.

This post synthesises every published solution writeup we could find. Scanning all 292 forum topics, the "All Rank Solution" index thread and the leaderboard's writeup links turned up **15 writeups, all covered here**: ten from the top 20 (ranks 1, 2, 3, 4, 5, 9, 13, 16, 18, 19) and five from further down (21, 22, 26, 156 and 235). Every top-10 writeup gets its own section built from the writeup, its comment thread and, where the team published them, its repository, notebook and model cards, with the code excerpts and ablation tables they contain; the rest get a paragraph or a sentence each, grouped by approach. The ten top-20 teams that published nothing are named in the scorecard and marked "no writeup"; we do not guess their methods.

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

sayoulala's insight: you cannot run 70B in the notebook, but you can run it *on the training set*, off Kaggle, and teach a 9B model to reproduce its full probability distribution, not just the hard human label. The teacher's probabilities carry information the one-hot label throws away: "this was a near tie, B slightly better" is a far richer target than "B". If you want the general mechanism, our posts on [knowledge distillation fundamentals](/blog/machine-learning/edge-ai/knowledge-distillation-fundamentals) and [distillation in LLMs](/blog/machine-learning/large-language-model/distillation-in-llm) build it from scratch.

Three sources describe the solution, and they do not say exactly the same thing. The [Kaggle writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527629) gives the pipeline and the per-fold scores. The author's replies in its comment thread add the loss, the scheduler, the hardware and the merge. The [BlackPearl GitHub repository](https://github.com/shyoulala/LMSYS_BlackPearl) holds the full training code, the run scripts and the prize "model summary" PDF (as a Jupyter checkpoint copy), which adds the compute timeline and the author's own list of findings. Where the code and the prose disagree, this section says so. The author, Zhou Yang, works as an LLM algorithm engineer at Meituan; this was his first solo gold, built "on and off for about a month" according to the summary PDF.

### The pipeline, from the code

**Data.** Kaggle train, the 33k Arena rows, and "ut" data: UltraFeedback converted to competition format, the set Darek Kleczek shared in the [external data thread](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/499756). Note UltraFeedback's labels come from GPT-4 as a judge, not humans. `prepare_data_ut.py` keeps only rows under 1,200 words and deduplicates by id. Every training row also appears with A and B swapped, which doubles the data; the summary PDF lists this as the only augmentation.

**Input.** One flat template for train and test: `User question: """…"""`, `Answer A: """…"""`, `Answer B: """…"""`. At inference `predict_test.py` cuts the prompt to 256 tokens and each response to 700 words, then trims the longer response token by token until the whole thing fits. Simple by comparison with CAST's per-round budget below; distillation, not formatting, was where this team spent its effort.

**Backbones.** Llama-3-70B-Instruct, Qwen2-72B-Instruct and gemma-2-9b-it, each loaded as `AutoModelForSequenceClassification` with three labels (A wins, B wins, tie). The 70B and 72B models train as QLoRA (4-bit NF4, double quantisation, bf16 compute); the Gemma student trains as plain bf16 LoRA. All seven projection matrices plus `lm_head` get adapters with **r=64, alpha=128**, dropout 0.05, and the classification head `score` is trained in full. Training length is 1,024 tokens, two epochs, global batch 64 (8 GPUs x 8 for the teachers; 8 x 2 x 4 accumulation for the student), cosine schedule with 100 warm-up steps, DeepSpeed ZeRO-2.

**Step 1, post-pretrain.** One epoch on UltraFeedback for all three models at lr 1e-5. The author's comment on why: "it involves using some slightly inaccurate data for classification training. It's still a 3-class classification." Unlike Team Danube's binary win/loss pretraining (5th), he kept the three-class head shape all the way through.

**Step 2, teachers per fold.** `StratifiedKFold(n_splits=5, random_state=2025)` on the label. For each fold, the training split is four fifths of Kaggle train plus all of the 33k set; the dev split is the remaining fifth of Kaggle train only, so validation never sees the external data. Both teachers fine-tune from their post-pretrained adapters at lr 1e-5, then `predict_train.py` writes their raw logits for the training rows.

**Step 3, distil.** `merge_logits.py` joins six numbers onto every Gemma training row: Qwen's three logits, then Llama's three. The student fine-tunes on those at lr 5e-5, evaluating every 400 steps and keeping `best_val_loss_model`.

**Step 4, merge.** Average the five fold students' LoRA tensors into one adapter, head included ("Simply average the five matrices of the classification heads"), and merge it into the base.

**Step 5, quantise and infer.** GPTQ 8-bit (`bits=8, group_size=128`, calibrated on 128 random training texts), then two copies of the same model on the two T4s: GPU 0 scores the original order and GPU 1 the swapped order, and the swapped probabilities are un-swapped and averaged per row. Our [GPTQ and AWQ post](/blog/machine-learning/edge-ai/llm-quantization-weight-only-gptq-awq) covers why 8-bit weight-only quantisation of a 9B model costs almost nothing in accuracy.

![Five folds, two teachers, five students, one averaged adapter](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-21.webp)

### The loss, as the code actually writes it

The writeup only says "at least three loss for training", and the author's reply to a question about it is two words: "KL loss". The training script is more precise. It computes **five terms and averages them with equal weight**: cross-entropy against the human label, then for each teacher a KL divergence from the teacher's softmax to the student's log-softmax, plus a cosine-embedding loss between the two probability vectors. Temperature is 1 (a `T = 2.` line sits commented out above it). The repository carries no licence file, so the code is not reproduced here; the pseudocode below follows `train_ce_model_nice_memory_grad_gemma2_double_16bit.py` (lines 538 to 576 at commit `05ac9b9`) term for term:

```python
# Pseudocode of BlackPearl's distillation loss (repo has no licence; paraphrased, not copied)
# logits: student [B, 3]; grads: teacher logits [B, 6] = Qwen2 (cols 0-2) | Llama3 (cols 3-5)
p_qwen, p_llama = softmax(grads[:, :3] / T), softmax(grads[:, 3:] / T)    # T = 1
loss = ( cross_entropy(logits, human_label)
       + kl_div(log_softmax(logits / T), p_qwen)  + cosine_loss(p_qwen,  softmax(logits / T))
       + kl_div(log_softmax(logits / T), p_llama) + cosine_loss(p_llama, softmax(logits / T)) ) / 5
```

Read it line by line. The teachers' columns are stored as *raw logits* (the softmax line in `predict_train.py` is commented out), so the student-side `softmax` turns them into proper distributions. The KL terms carry the distillation signal: they are zero only when the student's three probabilities equal the teacher's. The cosine terms push in the same direction but ignore scale, a second, gentler pull toward the teacher's *shape*. The hard-label cross-entropy keeps the student honest about what the human actually picked. Equal weights mean the hard label gets one fifth of the objective and the teachers four fifths.

Here is that objective as a runnable toy on one battle, with numbers we made up for the logits (the human voted B):

```python
# toy_distill.py: one battle through the five-term loss (our toy, T=1, weights 1/5)
import torch, torch.nn.functional as F
student = torch.tensor([[0.2, 0.9, 0.4]])         # logits: A wins, B wins, tie
qwen    = torch.tensor([[0.1, 1.2, 0.6]])         # teacher 1 raw logits
llama   = torch.tensor([[-0.2, 1.0, 0.8]])        # teacher 2 raw logits
label   = torch.tensor([1])                       # the human voted B
kl  = torch.nn.KLDivLoss(reduction="batchmean")
cos = torch.nn.CosineEmbeddingLoss()
one = torch.ones(1)
ls = F.log_softmax(student, 1); ps = F.softmax(student, 1)
terms = {
  "CE(hard label)": F.cross_entropy(student, label),
  "KL(Qwen)":  kl(ls, F.softmax(qwen, 1)),
  "cos(Qwen)": cos(F.softmax(qwen, 1), ps, one),
  "KL(Llama)": kl(ls, F.softmax(llama, 1)),
  "cos(Llama)": cos(F.softmax(llama, 1), ps, one),
}
for k, v in terms.items(): print(f"{k:15s} {v.item():.4f}")
print("student p  ", [round(x, 3) for x in ps[0].tolist()])
print("Qwen p     ", [round(x, 3) for x in F.softmax(qwen, 1)[0].tolist()])
print("Llama p    ", [round(x, 3) for x in F.softmax(llama, 1)[0].tolist()])
print(f"total (mean of 5) {sum(terms.values()).item() / 5:.4f}")
```

```console
$ python3 -I toy_distill.py
CE(hard label)  0.7434
KL(Qwen)        0.0113
cos(Qwen)       0.0077
KL(Llama)       0.0369
cos(Llama)      0.0237
student p   [0.236, 0.475, 0.288]
Qwen p      [0.177, 0.531, 0.292]
Llama p     [0.142, 0.472, 0.386]
total (mean of 5) 0.1646
```

![One battle through the five-term loss: the hard label dominates the value, the teachers shape the distribution](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-20.webp)

Two things fall out of the toy. First, the hard-label term dominates the *value* (0.74 against a few hundredths), so a loss curve for this objective mostly tracks ordinary cross-entropy. Second, the teacher terms are what disagree with each other: Qwen wants more mass on B, Llama wants more on tie. The student is pulled toward a compromise of the two teachers, which is exactly the ensemble effect the author describes in the summary PDF: "When distilling two models into a 9B model, it can achieve a similar effect to merging the two models."

### Ablations: what the team measured

BlackPearl published no component-by-component ablation table. What exists is the per-stage cross-validation, the leaderboard ladder and a few sentences of findings in the comments. Here are the numbers, recomputed:

| Model (log loss, lower is better) | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean |
|---|---|---|---|---|---|---|
| Qwen2-72B teacher | 0.875 | 0.881 | 0.869 | 0.880 | 0.875 | 0.876 |
| Llama-3-70B teacher | 0.874 | 0.877 | 0.877 | 0.873 | 0.873 | 0.8748 |
| Distilled Gemma-2-9B | 0.862 | 0.876 | 0.858 | 0.872 | 0.868 | 0.8672 |

| Submission | Score |
|---|---|
| Merged LoRA, GPTQ 8-bit, no TTA | 0.882 public (old test set) |
| Same, with swap TTA | 0.876 public (old test set) |
| Final | **0.96898 private** (replacement test set) |

![Per-fold CV: the distilled 9B student beats both teachers on every fold](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-19.webp)

**The student beats both teachers on every one of the five folds**, by 0.001 to 0.012 against the better teacher on each fold, and by about 0.008 on the mean. Two caveats keep that from being magic. The teachers trained at 1,024 tokens with QLoRA on a 4-bit base, the student at 1,024 in bf16, so the comparison is not purely about model size. And the student's targets are a two-teacher average plus the human label: it is closer to an ensemble of the teachers than to either one, and an ensemble of two models scoring 0.876 and 0.875 would itself be expected to land below both. Swap TTA was worth 0.006 on the old public board, the largest single inference-time gain the team reported.

The sentences in the comment thread are the closest thing to ablations, and they are worth taking literally:

- **Learning rate matters more than anything else he mentions.** "A difference of 1e-5 to 5e-5 can result in 0.01 point." The student trained at 5e-5; the teachers at 1e-5.
- **Teacher size matters.** "For distillation, a larger model should be used. When distilling smaller models, use the post-pretrained models." He wrote this in reply to Valentin Werner (21st), whose team said distillation "mostly resulted in overfitting".
- **Two teachers are more stable than one.** "Distilling with multiple models can improve stability." No single-teacher number was published.
- **Length versus TTA.** "I think a longer length could yield more benefits, but the benefits from TTA outweigh those from a longer length." 2,000 tokens was the longest that fit the nine hours with two passes.
- **The noise floor.** From the summary PDF: "even with a 70B model, the training loss can only be reduced to around 0.7x." Arena labels are noisy enough that even the teachers cannot fit them.

What is *not* published: the score without distillation, the score with one teacher, the effect of the UltraFeedback post-pretraining, and temperature. Treat claims about which of those carried the gain as inference.

### LoRA averaging, and why it was allowed to work

`merge_lora.py` is fifteen lines: load the five `best_val_loss_model/adapter.bin` files, add every tensor across the five, divide by five, save. There is no SLERP, no TIES, no weighting by fold score. Several grandmasters in the thread said separate-run weight averaging had never worked for them (Psi from 5th, heartkilla from 13th); Valentin Werner's team saw "less than .001" from it and scrapped it. The author: "Previously, I also thought that directly merging parameters from multiple folds wouldn't work, but in this competition, I actually succeeded. I observed that the differences in parameters for each layer were very small."

That last observation is the condition that makes it legal. Averaging A and B separately is not the same as averaging the low-rank products $BA$; the gap between the two is second order in how far the folds drift apart. A toy makes the scaling visible:

```python
# lora_avg.py: mean(B) @ mean(A) vs mean(B @ A), for small and large fold drift (our toy)
import torch
torch.manual_seed(0)
d, r = 64, 8
A0 = torch.randn(r, d) * 0.02           # shared starting point (same init in every fold)
B0 = torch.zeros(d, r)
def fold_run(scale):
    g = torch.Generator().manual_seed(int(scale * 1000))
    A = A0 + scale * torch.randn(r, d, generator=g) * 0.02
    B = B0 + 0.05 * torch.randn(d, r, generator=g) * 0.02 + 0.01
    return A, B
for scale in (0.05, 1.0):
    runs = [fold_run(scale + k / 100) for k in range(5)]
    A_bar = sum(a for a, _ in runs) / 5
    B_bar = sum(b for _, b in runs) / 5
    delta_avg_of_parts = B_bar @ A_bar
    delta_avg_of_products = sum(b @ a for a, b in runs) / 5
    err = (delta_avg_of_parts - delta_avg_of_products).norm() / delta_avg_of_products.norm()
    print(f"fold drift {scale:4.2f}: relative gap between mean(B)@mean(A) and mean(B@A) = {err:.3f}")
```

```console
$ python3 -I lora_avg.py
fold drift 0.05: relative gap between mean(B)@mean(A) and mean(B@A) = 0.003
fold drift 1.00: relative gap between mean(B)@mean(A) and mean(B@A) = 0.037
```

With five folds that share the same post-pretrained start, the same data order logic and four fifths of the same rows, the adapters stay close, and averaging the parts approximates averaging the updates. Teams that averaged runs from *different* starts or different data saw nothing, which is what the arithmetic predicts.

### A detail the writeup does not mention: in-sample soft labels

Read `run_pipeline.sh` and the teacher step writes logits for `${name}fold${fold}/train.parquet`: the same rows the teacher just trained on, despite the output folder being called `oof`. So the soft targets are **in-sample** teacher predictions, not out-of-fold ones. This is our reading of the code, not something the author states. It matters for anyone copying the recipe: in-sample targets are more confident than honest out-of-fold ones, which is a form of label sharpening, and it may be part of why the student could beat its teachers on dev. It also means the recipe is cheaper than it looks, since there is no separate inference over held-out folds per teacher.

### Compute and budget

From the repository README and the author's replies: one machine, **8x A100 80GB**, 128 CPU cores, 768 GB RAM; PyTorch 2.3.1. Per the summary PDF, one 70B-class fold plus inferring its training probabilities took about one day, the UltraFeedback post-pretraining about one day (the README says 2.5 days for all three models), and each Gemma fold half a day, for "about 15 days" in total. The PDF's own subtotals do not add up cleanly, so take 15 days of 8x A100 as the author's estimate, not a derived figure. The [Nebius competition review](https://nebius.com/blog/posts/chatbot-arena-competition-review) independently confirms the 8x A100 80G cluster.

![About 15 days of 8x A100 for training, two T4s for one 8-bit model at inference](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-22.webp)

At inference only the student ships. The submission is one GPTQ 8-bit Gemma-2-9B at 2,000 tokens, batch 8, run once per T4 (original order on one card, swapped on the other). He nearly lost the win to operations: "In the final submission, I had one sub that also failed to run because I deleted another model that I had uploaded."

### Why it beat rank 2

The gap from 1st to 2nd (0.00527) is larger than the gap from 5th to 20th. Rank 2 also used big models as teachers, but through hard *pseudo-labels on new rows*; BlackPearl used *soft logits on the training rows*. Both are distillation; the difference is what travels. Pseudo-labels on fresh data give the student more examples. Logits on the training data give the student a better target for the examples it already has, so the human-label noise is diluted by two strong, smooth opinions on every row. With labels this noisy (the training loss floor of about 0.7 even for a 70B model), cleaning the target beat adding more noisy targets. And because the student is a single merged 8-bit model, BlackPearl could spend the whole nine-hour budget on one strong model with TTA, while rank 2 had to fit two full-precision models and gave up TTA.

**Assessment.** The real source of the gain is the soft target from two 70B-class teachers; LoRA averaging and GPTQ are what made that gain deployable, not what created it. It is the most transferable idea in the competition: any team that can afford big-model training off-box and has a capped inference box can use it, and the WSDM Cup winners a few months later built directly on it. The fragile parts are the ones the author himself flagged: the learning-rate sensitivity (0.01 between two reasonable values), the need for a post-pretrained teacher, and weight averaging that only works because the folds stayed close. Its cost is the other honest caveat: 15 days of 8x A100 is out of reach for most Kaggle teams, and the third-place team, who were "totally convinced distillation from larger models was the key", could not make it work with smaller compute.

## 7. Ranks 2 to 9 in depth

Five more top-10 teams published, and four of them released code. Each bet on a different way to get more preference signal into a 9B model than 55k noisy votes contain. The sections below follow each team's own sources: the Kaggle writeup and its comments, the repository at a pinned commit, and the submission notebook.

### 2nd: [Rist] pref, full fine-tuning and a kernel rewrite

![Full swap puts each battle and its mirrored twin in one optimizer step](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-9.webp)

tascj, liushuzhi (called sakaku in the repo) and kapenon published the [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527685), the [complete training code](https://github.com/tascj/kaggle-lmsys-chatbot-arena) under Apache-2.0, and the [T4 inference notebook](https://www.kaggle.com/code/tascj0/lmsys-0805/notebook?scriptVersionId=191245382). It is the most complete engineering record in the competition. Two of the three became Grandmasters with it.

**What they did.** They took the opposite road from everyone else on model fit: **no LoRA at all**. They trained every parameter in BF16, using an optimizer with **Kahan summation** to keep BF16 updates accurate, which let a 7B model train on one A100 80G and the 9B on two. The last ten days ran on 4x A100 80G. LoRA was never tried: a prior from experience, not an ablation.

**The three stages.** Validation was a `StratifiedGroupKFold` split grouped by prompt, 20% held out, so the same prompt never sits on both sides.

| Stage | Models (val log loss, no TTA) | Data |
|---|---|---|
| 1 | gemma-2-9b-it 0.891; gemma-2-27b-it 0.883; ArmoRM-Llama3-8B 0.899; mean ensemble **0.876** | 55k + 21k deduplicated 33k |
| 2 | gemma-2-9b, ArmoRM-Llama3-8B trained on soft labels | **240k** pseudo-labelled rows: 110k pairs built from lmsys-chat-1m, 130k from five public preference sets screened with a 1.5B model |
| 3 | from the stage-2 weights: gemma-2-9b 0.884; Llama3-8B 0.890; ensemble **0.876 to 0.877** | 55k + 21k again |

The pseudo labels are the plain mean of the three stage-1 models' probabilities (`scripts/prepare_pseudo_label.py`), stored as floats and trained with ordinary `F.cross_entropy` against a soft target. The 130k external rows come from Capybara-Preferences and four RLHFlow "standard" sets (PKU-SafeRLHF, Argilla-Math-DPO, CodeUltraFeedback, HelpSteer). Gemma-2-27B was hard to train until tascj, comparing with kapenon's code, set batch size 80 and turned gradient clipping off; it served only as a stage-1 teacher. tascj's own regret: "TTA was not applied when generating pseudo labels (my mistake)."

![Three stages: a three-model ensemble teaches two models to match it](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-25.webp)

Read the table as a distillation story. Stage 1's three-model ensemble reached 0.876, better than any member. After 240k rows of its soft labels, two stage-3 models reached the same 0.876 to 0.877: the knowledge of a 27B model moved into a 9B and an 8B, through labels on fresh data rather than logits on the training rows. That is the same idea as 1st place by a different route.

**Ablations they reported.** Their writeup has the cleanest small ablations in the competition:

| Change | Effect on val log loss |
|---|---|
| Random A/B swap vs none | "improves val log_loss a bit" |
| **Full swap** (original and swap in the same optimizer step) vs random swap, gemma-2-9b | **-0.003, stable** |
| + PAB and PAPB input formats, same trick | -0.001 |
| PAPB (prompt-A-prompt-B) vs PAB (prompt-A-B) | better at 1.5B, "not much difference" at 7B and above |
| Gemma-2 logit softcapping on vs off (9B) | "doesn't have much impact" |
| Llama3 on 80% vs all data, old public board | 0.873 vs 0.869 |
| 2:1 ensemble of Gemma and Llama3, old public board | 0.868 |

**The full-swap code.** The trick lives in the dataset, not the loss. From [`human_pref/data/dataset.py`](https://github.com/tascj/kaggle-lmsys-chatbot-arena/blob/83cd93d50b9283c18711e8c63e4e1c6399c7b9ce/human_pref/data/dataset.py#L33-L50) (Apache-2.0):

```python
    def __getitem__(self, idx):
        data = self.df.iloc[idx].to_dict()
        ret = [processor.build_input(data) for processor in self.processor]
        if self.include_swap:
            data_swap = copy.deepcopy(data)
            data_swap["model_a"] = data["model_b"]
            data_swap["model_b"] = data["model_a"]
            data_swap["response_a"] = data["response_b"]
            data_swap["response_b"] = data["response_a"]
            data_swap["winner_model_a"] = data["winner_model_b"]
            data_swap["winner_model_b"] = data["winner_model_a"]
            ret.extend(
                [processor.build_input(data_swap) for processor in self.processor]
            )
        # a list of samples
        # maybe including swapped samples
        # maybe including samples from multiple processors
        return ret
```

Line by line: each processor (PAB, PAPB) renders the row once; if swapping is on, a deep copy exchanges models, responses *and* the two win columns (tie stays), and is rendered by every processor again. The method returns a *list*, so one dataset index yields up to four sequences. The collator flattens that list into the same batch, and [`main.py`](https://github.com/tascj/kaggle-lmsys-chatbot-arena/blob/83cd93d50b9283c18711e8c63e4e1c6399c7b9ce/main.py#L153-L173) splits each batch into token-budgeted micro-batches, scales each micro-batch loss by its share of the batch (`loss * (micro_batch["batch_size"] / total_batch_size)`), calls `backward()` on each, and steps the optimizer once. A row and its mirror therefore always meet in the same `optimizer.step()`, which is the condition tascj says matters "to avoid overfitting". The stage-3 Gemma config uses a batch of 400 rows, so every step sees up to 1,600 sequences.

**Why full swap beat random swap.** With random swapping, a step can see "A wins" for a row without ever seeing the mirrored "B wins": the position bias is cancelled only on average over an epoch. With full swap, the gradient from each pair is antisymmetric by construction, so any component of the update that favours a position cancels inside the step. The cost is doubled training time. The gain, 0.003, is about the gap between 4th and 9th place.

**Kahan summation, and why BF16 needs it.** A BF16 number stores 7 mantissa bits, so just below and above 1.0 the gap between representable values is about 0.0078. An update of 0.001 is rounded away every time. Kahan summation keeps a second BF16 buffer with the rounding error and adds it back on the next step. The optimizer is Meta's `AnyPrecisionAdamW`, vendored into the repo under the Llama 2 Community License; its core, from [`human_pref/anyprecision_optimizer.py`](https://github.com/tascj/kaggle-lmsys-chatbot-arena/blob/83cd93d50b9283c18711e8c63e4e1c6399c7b9ce/human_pref/anyprecision_optimizer.py#L165-L175) (Copyright Meta Platforms, Inc.):

```python
                # lr update to compensation
                if use_kahan_summation:
                    compensation = state["compensation"]

                    compensation.addcdiv_(exp_avg, centered_variance, value=-step_size)

                    # update weights with compensation (Kahan summation)
                    # save error back to compensation for next iteration
                    temp_buffer = p.detach().clone()
                    p.data.add_(compensation)
                    compensation.add_(temp_buffer.sub_(p.data))
```

The Adam step is added to `compensation` rather than to the weight. The weight then absorbs as much of `compensation` as BF16 can represent, and `temp_buffer - p` (old minus new weight, that is, minus what was actually applied) is added back, so the buffer keeps exactly the part that was rounded off. Our toy, the same arithmetic on a single weight:

```python
# kahan.py: 1,000 updates of -0.001 to a BF16 weight of 1.0 (our toy)
import torch
w_naive = torch.tensor(1.0, dtype=torch.bfloat16)
w_kahan = torch.tensor(1.0, dtype=torch.bfloat16)
comp = torch.tensor(0.0, dtype=torch.bfloat16)
w_fp32 = torch.tensor(1.0, dtype=torch.float32)
update = -1e-3
for step in range(1, 1001):
    w_naive += update                     # plain bf16 add
    comp += update                        # Kahan: add update to the compensation buffer
    tmp = w_kahan.clone()
    w_kahan += comp                       # apply compensated update
    comp += (tmp - w_kahan)               # keep what bf16 rounding threw away
    w_fp32 += update
    if step in (1, 10, 100, 500, 1000):
        print(f"step {step:4d}  fp32 {w_fp32.item():.4f}  bf16 {w_naive.item():.4f}  bf16+Kahan {w_kahan.item():.4f}")
```

```console
$ python3 -I kahan.py
step    1  fp32 0.9990  bf16 1.0000  bf16+Kahan 1.0000
step   10  fp32 0.9900  bf16 1.0000  bf16+Kahan 0.9883
step  100  fp32 0.9000  bf16 1.0000  bf16+Kahan 0.8984
step  500  fp32 0.5000  bf16 1.0000  bf16+Kahan 0.5000
step 1000  fp32 0.0000  bf16 1.0000  bf16+Kahan 0.0006
```

![Plain BF16 rounds every small update away; the Kahan buffer keeps them](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-23.webp)

Plain BF16 never moves. With Kahan compensation the weight tracks the FP32 reference to within one BF16 step. At the team's learning rate of 2.5e-6 every real update is far smaller than 0.0078, so without this trick full fine-tuning in BF16 would mostly not train at all. The configs: `AnyPrecisionAdamW`, lr 2.5e-6, betas (0.9, 0.99), weight decay 0.01, one epoch, 10% linear warm-up then linear decay, FSDP `SHARD_GRAD_OP`, no gradient clipping, "4 or 5 learning rates" tried.

**Two smaller tricks.** The head is a two-layer MLP (dropout, Linear to h/2, dropout, GELU, Linear to 3) re-initialised after model creation, because the stock `ForSequenceClassification` head gave a high loss early on; the config comment reads "Gemma2ForSequenceClassification init is weird". And in training, the last decoder layer computes the query only for the final token (`modeling_gemma2_fast.py`), since only that token feeds the head.

**What inference cost.** The final submission was one gemma-2-9b and one Llama3-8B in fp16, no TTA, with the Llama input A/B swapped so the two models see opposite orders. To fit both at about 4,340 tokens (4,096 of conversation plus the judge instruction) inside nine hours on two T4s, tascj rewrote the inference stack: sequences packed with `cu_seqlens` so there is no padding anywhere; Triton kernels ported from lightllm (attention, with softcapping added) and lmdeploy (RMSNorm, rotary embeddings); and layers split evenly over the two GPUs with a pipelined loop.

![Layer-split pipelining plus packed sequences on two T4s](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-24.webp)

The pipeline, in tascj's words from the comments: split the layers with `device_map`, then in each loop iteration run the second half of the previous micro-batch and the first half of the current one. Because CUDA launches are asynchronous, the two cards overlap and only synchronise on the cross-device copy. One discrepancy to know about: the writeup's best old-board ensemble is 2:1, while the notebook version we could pull averages 1:1; which version was the selected submission is not documented.

**Assessment.** The source of 2nd place's gain is the stage-1 ensemble acting as a teacher through 240k soft labels, with full swap as the most reliable small win. Full swap is cheap, general and transfers to any pairwise model; adopt it before anything else here. Full fine-tuning with Kahan summation is elegant but carried no published delta against LoRA, so it is a choice, not a proven gain; 3rd place found full fine-tuning "wasn't clearly better" than LoRA. The inference rewrite is the part most teams could not copy: it bought two full-precision models and long context, and it is pure engineering skill, transferable to production serving but not a modelling insight. Compared with 1st place, [Rist] moved the teacher's knowledge with labels on new data; BlackPearl moved it with logits on the training data and could afford TTA. The 0.005 between them says the second route was better here.

### 3rd: In The Arena, reward models and half a million new battles

![Data factory: Arena prompts, open-LLM responses, ensemble soft labels, 500k+ pairs](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-10.webp)

Raja Biswas and Mark Tenenholtz wrote two writeups in [one thread](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527766) and each published his own code under MIT: [Mark's repository](https://github.com/mtenenholtz/lmsys-chatbot-arena-solution) and [Raja's repository](https://github.com/rbiswasfc/lmsys-arena), plus the [submission notebook](https://www.kaggle.com/code/conjuring92/lmsys-3rd-place-submission). The training mixes are public Kaggle datasets too (the stage-2 mix is about 940 MB). They had two ideas.

**First, start from reward models, not chat models.** Mark's Gemma backbone is [`sfairXC/FsfairX-Gemma2-RM-v0.1`](https://huggingface.co/sfairXC/FsfairX-Gemma2-RM-v0.1), a Bradley-Terry reward model on Gemma-2-9B; Raja's Llama backbone is [`RLHFlow/pair-preference-model-LLaMA3-8B`](https://huggingface.co/RLHFlow/pair-preference-model-LLaMA3-8B), a model that already reads two responses and says which is better. Both come from the [RLHF Workflow](https://arxiv.org/abs/2405.07863) recipe. The Gemma reward model alone "would have scored roughly 0.895 on the LB". Mark's configs folder shows how wide the search was: ArmoRM, Gemma-2-27B, SimPO and SPPO Gemmas, GLM, InternLM, Mathstral, Mistral and Mistral-Nemo, Qwen2, Starling, Zephyr, Llama-3.1 and more all have configs. Our post on [reward modeling from human preferences](/blog/machine-learning/reinforcement-learning/reward-modeling-from-human-preferences) explains what those checkpoints already know.

The pair-preference card is worth reading for a reason the writeup does not raise: its own usage example already swaps A and B "to mitigate position bias", and its prompt format, `[CONTEXT] … [RESPONSE A] … [RESPONSE B] …`, is the one Raja's dataset code uses. Raja fine-tuned the model in the exact input shape it was pretrained on. One caution for anyone reusing RLHFlow checkpoints on this task: the RLHFlow reward-modelling README says one of its later preference mixes adds data from this Kaggle competition. Whether the specific checkpoints used here saw any of it is not documented; it is a provenance question worth asking before trusting a validation score.

**Second, manufacture data.** `scripts/vllm_generate.py` takes the first 500,000 conversations of a seeded shuffle of lmsys-chat-1m, gives each to one randomly chosen open model, regenerates every assistant turn, and pairs the new conversation with the *original* lmsys-chat-1m answer, with sides randomised. Sampling is temperature 0.7, top_p 0.9, max 1,024 new tokens. From [Mark's repository](https://github.com/mtenenholtz/lmsys-chatbot-arena-solution/blob/b306b92cd07fe3b759d13001602842b273086004/scripts/vllm_generate.py#L125-L150) (MIT):

```python
    sampling_params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=1024)

    model_ds = ds.filter(lambda x: x['model'] == model_name)
    lengths = model_ds.unique('turns')
    for length in lengths:
        length_ds = model_ds.filter(lambda x: x['turns'] == length)
        prompts = length_ds['prompt']

        turn_chats = []
        for turn in range(length):
            turn_prompts = [[{'role': 'user', 'content': p[turn]}] for p in prompts]
            if turn == 0:
                turn_chats += turn_prompts
            else:
                for i, p in enumerate(turn_prompts):
                    c = turn_chats[i]
                    c += p
                    turn_chats[i] = c
            
            tokenized_prompts = [tokenizer.apply_chat_template(p, add_generation_prompt=True) for p in turn_chats]
            generations = llm.generate(prompt_token_ids=tokenized_prompts, sampling_params=sampling_params)
            for i, response in enumerate(generations):
                turn_chats[i] += [{'role': 'assistant', 'content': response.outputs[0].text.strip()}]

        length_ds = length_ds.add_column('generated_conversation', turn_chats)
        all_ds.append(length_ds)
```

Line by line: rows are grouped by generator model, then by **number of turns**; within one group, turn 1 of every conversation is generated in one `llm.generate` call, then each answer is appended and turn 2 is generated, and so on. Grouping by turn count means every conversation in a vLLM batch needs the same number of sequential generate calls, so no batch waits on one long chat. The writeup's reason: "output tokens are much slower than prompt tokens", so the unit to balance is generation rounds, not prompt length. vLLM's continuous batching beat CTranslate2 on throughput. Seven generators are active in the repo (Qwen2-7B, Phi-3-small, Yi-1.5-9B, Starling-7B, Qwen1.5-14B-AWQ, Llama-3-8B, Mistral-7B-v0.3); Raja's writeup names gemma-2-9b-it and Llama-3.1-8B too, so the exact list behind the 500k is not certain.

**Labelling it.** `oof_optimization.py` fits blend weights for the baseline models and their TTA versions with scipy's Powell minimiser on out-of-fold log loss, and the blended probabilities become float targets. [`llm_train_pseudo.py`](https://github.com/mtenenholtz/lmsys-chatbot-arena-solution/blob/b306b92cd07fe3b759d13001602842b273086004/llm_train_pseudo.py#L72-L98) shows the final pool: the ORPO-DPO mix and the 500k generated pairs, with UltraFeedback, Preference Collection and Capybara commented out, the code record of the writeup's "UltraFeedback didn't help any more than just using the ORPO DPO dataset". Gemma2-RM trained with these pseudo-labels reached 0.880 without TTA at 8k length. A second round added little.

**Ablations they reported.** No CV table was published; these are the deltas from the writeup and comments:

| Change | Effect | Note |
|---|---|---|
| Gemma2 reward model as backbone, no pseudo-labels | about 0.895 public | starting point |
| + pseudo-labels (500k + ORPO-DPO mix) | 0.880 public, no TTA, 8k | about 0.015, the largest |
| A/B flip TTA | about 0.007 per backbone | about 0.003 on the final pseudo-labelled sub, "significantly larger" on non-PL models |
| Disable Gemma-2 logit softcapping | about 0.002 on CV and LB | "as simple as setting the config to None" |
| Second pseudo-label round | "didn't make much of a difference" | |
| Raja's Llama pair-preference baseline | 0.913 original public | label smoothing 0.03, ~300 high-loss rows removed |

![What each of 3rd place's changes was worth, as the team reported it](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-26.webp)

The TTA row deserves its own reading: flipping A and B at inference helps less on pseudo-labelled models, because the pseudo-labels were themselves made by a TTA-averaged ensemble. The symmetry was already baked into the targets.

**The code for softcapping and the backbone.** Mark's [`llm_qlora.py`](https://github.com/mtenenholtz/lmsys-chatbot-arena-solution/blob/b306b92cd07fe3b759d13001602842b273086004/llm_qlora.py#L227-L258) (MIT), with its commented-out lines removed:

```python
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    model = Model(config, model_name, quant_config=quant_config, pad_token_id=tokenizer.pad_token_id)
    model.config.pad_token_id = tokenizer.pad_token_id
    if 'no_cap' in exp_name:
        model.config.attn_logit_softcapping = None

    lora_config = LoraConfig(
        r=arguments.lora_r,
        lora_alpha=arguments.lora_alpha,
        lora_dropout=0. if not hasattr(arguments, 'lora_dropout') else arguments.lora_dropout,
        target_modules=arguments.target_modules,
        bias='none',
        task_type=TaskType.SEQ_CLS,
        inference_mode=False,
        modules_to_save=[
            'score', 'lstm',
        ],
```

The base loads in 4-bit NF4 with double quantisation and bf16 compute: standard QLoRA. `Model` is a thin wrapper that puts a bias-free three-way linear head on the last non-pad token. The softcapping switch is a config flag set when the experiment name contains `no_cap`. One caution from reading, not running: the wrapper loads its backbone through a separate `AutoModel.from_pretrained` call, so it is not obvious from this file alone that the flag reaches Gemma's attention layers; Danube's notebook (5th) sets the same flag directly on a `Gemma2Model`, which is unambiguous. The writeup's 0.002 is the citable fact. Gemma-2 caps attention logits with $c \cdot \tanh(x / c)$; removing the cap changes the function the pretrained weights were trained under, and the team's explanation is empirical, not mechanistic. 2nd place, by contrast, found the cap "doesn't have much impact". The LoRA config is r=64, alpha=16, all seven projections, lr 1e-4, one epoch, length 1,800 for training and 8,192 for validation.

**Raja's side: truncation and soft targets.** Raja kept the first two and last two turns of chats longer than four turns, and cut any side longer than 4,096 characters to its first and last 2,048 with a marker. From [`code/r_gemma/lmsys_dataset.py`](https://github.com/rbiswasfc/lmsys-arena/blob/4007b8dfdb4c19899252962ff7f690e5f7038c86/code/r_gemma/lmsys_dataset.py#L27-L33) (MIT):

```python
def truncate_text(text, max_char=4096):
    if len(text) <= max_char:
        return text

    max_char = max_char // 2
    text = text[:max_char] + "\n\n<unused1>\n\n" + text[-max_char:]
    return text
```

`<unused1>` is one of Gemma's reserved tokens: a marker the tokenizer already knows, so no new embedding has to be trained (Mark found that training new tag embeddings hurt). The loss in `lmsys_model.py` is a dense cross-entropy, `-(log_softmax(x) * target).sum(-1).mean()`, which accepts soft pseudo-labels and smoothed labels alike.

![Keep both ends of a long chat: first two turns, last two turns](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-27.webp)

Raja's stage-1 Gemma used LoRA r=16, alpha=32, lr 8e-6 with a separate head lr of 1e-6, length 1,600; stage 2 started from the stage-1 model merged and "headless" (head discarded) at length 1,664. Mark and Raja reached roughly the same scores with very different hyperparameters (lr 1e-4 against 8e-6), a reminder that LoRA recipes on this task had a wide plateau.

**Final submission and compute.** The writeup's final is Mark's Gemma2-RM (4,096 tokens, with TTA) plus Raja's Gemma (3,072 tokens), individually 0.880 and 0.896 public, both in 4-bit with length-bucketed batch sizes of 1, 4 and 8. The notebook version we could pull averages two of Mark's checkpoints instead, so which ensemble was selected is not certain. Mark trained on 2x RTX 4090 locally plus rented 4x to 8x A100, 4090 and H100 machines; Raja on 8x RTX 6000 Ada, about 12 hours for the Llama model and 20 for Gemma. Their stated regret: they did not realise 8-bit inference was faster than 4-bit, which would have bought room for proper TTA.

**What failed.** Gemma-2-27B ("couldn't get it to train properly"); distillation, which they were "totally convinced" was the key "but we couldn't get it right"; an auxiliary model-identity loss; Llama-3.1 (worse than Llama-3); new separator tokens; rsLoRA, LoRA+, DoRA, unfrozen embeddings and full fine-tuning (no significant gain); an LSTM head over hidden states, present in the code but switched off.

**Assessment.** The gain is mostly data: 500k fresh battles on real Arena prompts, soft-labelled by a reward-model ensemble, worth about 0.015, three times the next change. Reward-model starts were the second lever. The generation pipeline is the most transferable artefact here: it is a recipe for building a preference dataset for any domain where you own prompts but not labels, and the grouping-by-turns trick applies to any multi-turn generation job. Its weakness is that the labels can be no better than the ensemble that made them; 2nd place made the same bet with a stronger teacher (27B in the ensemble) and finished ahead. Softcapping removal is a cheap, fragile 0.002 that one other team could not reproduce, and the 4-bit inference regret is a plain lesson: measure inference speed before deciding what fits.

### 4th: CAST, the careful truncator

![CAST's 2,048-token budget with the overflowing round split 20/40/40](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-11.webp)

fufu2022 wrote the [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/529067) for a four-person team; teammate Daoyuan Li (Kaggle `distiller`) later published [the code](https://github.com/DaoyuanLi2816/Kaggle-4th-Place-Solution-LMSYS-Chatbot-Arena-Human-Preference-Predictions) under MIT, with a `competition/` folder described as "the exact code that produced the 4th-place submission, unchanged".

**What they did.** CAST kept the model simple and spent its effort on what goes into the context. The backbone was `gemma-2-9b-it` with `Gemma2ForSequenceClassification` and bf16 LoRA (r=64, dropout 0.05, all seven projections), chosen because it "performed much better than both Llama3 8b and Llama3.1 8b that we tested". Data was the official 55k plus the deduplicated 33k; they made 20 folds and trained on one (19/20 train, 1/20 validation) "to ensure more training data". Stage 2 pseudo-labelled **30,000** UltraFeedback rows with the stage-1 model and retrained from scratch on the union, "totaling over 100k". Training used 4x A100 40G: about 10 hours per stage-1 experiment and 15 for stage 2.

**The truncation, in their code.** The input is a "Round k" template (`## Round k:`, `### Prompt:`, `### Response A:`, `### Response B:`, then "Which response is better? [A or B or tie]"). From [`competition/1.train.py`](https://github.com/DaoyuanLi2816/Kaggle-4th-Place-Solution-LMSYS-Chatbot-Arena-Human-Preference-Predictions/blob/f4d2a3fbd0497e28673010787612d3dac04e7668/competition/1.train.py#L163-L187) (MIT, Copyright Daoyuan Li), with the inline comments shortened:

```python
    for ps, ras, rbs in zip(example['prompt'], example['response_a'], example['response_b']):
        one_input_ids = [tokenizer.bos_token_id]
        prev_tokens_num = 2 + len(final_p_tokens) # 2 for bos_token and eos_token
        for idx, (p, ra, rb) in enumerate(zip(ps, ras, rbs)):
            r_tokens  = tokenizer(f'\n\n## Round {idx+1}:' if idx else f'## Round {idx+1}:', add_special_tokens=False)["input_ids"]
            p_tokens  = tokenizer(f'\n### Prompt:\n{p}', add_special_tokens=False)["input_ids"]
            ra_tokens = tokenizer(f'\n\n### Response A:\n{ra}', add_special_tokens=False)["input_ids"]
            rb_tokens = tokenizer(f'\n\n### Response B:\n{rb}', add_special_tokens=False)["input_ids"]
            all_tokens_num = prev_tokens_num + len(r_tokens) + len(p_tokens) + len(ra_tokens) + len(rb_tokens)

            if all_tokens_num > max_length:
                remain_tokens_num = max_length - prev_tokens_num - len(r_tokens) - 3*len(dot_tokens)
                if remain_tokens_num >= 80:
                    p_tokens  =  p_tokens[:int(remain_tokens_num*0.2)] + dot_tokens if len( p_tokens) > int(remain_tokens_num*0.2) else  p_tokens
                    ra_tokens = ra_tokens[:int(remain_tokens_num*0.4)] + dot_tokens if len(ra_tokens) > int(remain_tokens_num*0.4) else ra_tokens
                    rb_tokens = rb_tokens[:int(remain_tokens_num*0.4)] + dot_tokens if len(rb_tokens) > int(remain_tokens_num*0.4) else rb_tokens
                    one_input_ids += r_tokens + p_tokens + ra_tokens + rb_tokens
                break
            else:
                prev_tokens_num = all_tokens_num
                one_input_ids += r_tokens + p_tokens + ra_tokens + rb_tokens
        
        one_input_ids += final_p_tokens + [tokenizer.eos_token_id]
```

Line by line: `prev_tokens_num` starts with the BOS/EOS pair and the closing question, so the question is always reserved. Each round is tokenised in its four parts and appended whole while it fits. At the first round that overflows, the remaining budget (minus room for three "......" markers) is split 20% prompt, 40% A, 40% B, each part cut only if it is longer than its share; if fewer than 80 tokens remain, the round is dropped. Either way the loop `break`s: later rounds are never seen. Each cut field keeps its beginning and loses its end, and earlier rounds are always complete. One trap if you copy from the repo: the README's copy of this function has the append dedented out of the `if`, which would append the untruncated round; the training script above is the correct one.

**Soft-label stage, in their code.** Stage 2 trains on the pseudo-labels as distributions, not argmax classes: `3.train_pl.py` overrides `compute_loss` with `nn.KLDivLoss(reduction='batchmean')` between `log_softmax(logits)` and the float labels. That is distillation from the team's own stage-1 model into a fresh one, on new prompts.

**Post-processing.** Two rules overwrite the model, with values "determined by observing the training set": if one response is empty (`[null]`, `[]`, `[""]` and similar), the non-empty side gets 0.88, the empty side 0.04, tie 0.08; if the two responses are identical, tie gets 0.88 and each side 0.06.

![CAST's two hard-coded rules and what they cost or save](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-28.webp)

The arithmetic says why to bother. When the rule is right, the row costs $-\ln 0.88 = 0.128$; a model that hedges at one third would pay ${1.099}$. When the rule is wrong it pays $-\ln 0.04 = 3.22$ or $-\ln 0.08 = 2.53$, so the 0.88 is a calibrated bet, not a certainty. On a few hundred degenerate test rows this is worth a few thousandths, about the size of most ablations in this post.

**Inference.** The same model at 3,072 tokens, two copies on the two T4s run in parallel threads (original order on one, swapped on the other), averaged with the A and B columns un-swapped. Rows sorted longest first, batch size 2.

**What the code disagrees with.** The writeup says LoRA alpha 16 and 4 per GPU; the repo YAML says alpha 4 and 2 per GPU with 4 accumulation steps, `adamw_8bit`, lr 2e-4, and `use_softcapping: false`. Which values the final model used is not stated. The code also shows they turned softcapping off, which the writeup never mentions.

**What it bought.** Fourth place and USD 20,000 with a single LoRA model plus TTA, no external teacher, no reward-model start. It is the only top-five team without reward pretraining. CAST published **no ablation numbers** at all: not for truncation against naive cutting, not for the pseudo-label stage, not for 2,048 against 3,072 tokens.

**Assessment.** The gain cannot be attributed from their evidence, so it has to be reasoned. Naive right-truncation of a multi-turn battle chops the end of response B, so the model judges one complete answer against half of the other. A per-field budget keeps both answers visible in equal measure, which is exactly the comparison the human made, and 13th and 16th both measured gains of 0.005 to 0.01 from smarter truncation and prompting. The 30k soft-label stage is a small self-distillation, likely worth less than the 240k to 500k rows of 2nd and 3rd. The truncation function is the most portable code in this competition: any long-context pairwise or listwise judge needs it. Its fragility is the fixed 20/40/40 split and 80-token floor, tuned by eye on this data.

### 5th: Team Danube, reward pretraining and nothing else

![Danube: UltraFeedback win/loss pretraining before fine-tuning, up to 0.020](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-12.webp)

Psi (Philipp Singer), dott and Pascal Pfeiffer published a [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527669) and the [inference notebook](https://www.kaggle.com/code/philippsinger/cool-crab-v44-rev-ff-sub/). The model weights sit in private Hugging Face repositories and the training configs were never released; training ran in [H2O LLM Studio](https://github.com/h2oai/h2o-llmstudio), the open-source fine-tuning tool two of the team help build.

**What they did.** No pseudo-labels, no distillation, no lmsys-chat-1m. They had fine-tuned top RewardBench models and noticed that RLHFlow's reward models fine-tuned better than the base and instruct versions of the same backbone, so they reproduced the recipe themselves: **pre-train Gemma-2-9B on UltraFeedback with binary win/loss**, then fine-tune on the competition data. They did not use the three-class UltraFeedback set shared on Kaggle, because they were "not confident enough about the source of it and where the ties even came from".

**The recipe, from the comments.** "Pretty much very similar settings as for fine-tuning, then merge, throw away the head and fine-tune." Details Psi added under questions:

| Pretraining variant | Result reported |
|---|---|
| Win/loss pretraining on UltraFeedback vs none | **"up to 20 points" on CV and public LB** (0.020 log loss) |
| Tuning the pretraining settings | "a few points on top" |
| MSE on reward-score difference instead of binary | "performed then similarly" |
| Different subsets or amounts of pretraining data | "not particularly crucial" |
| Keep the pretraining head instead of a fresh one | "a tiny bit worse, but still much better than without pretrain" |

The writeup does not define "points"; by Kaggle convention one point is 0.001, which reads as 0.020. That is the largest single change any team in this competition reported.

**Final models.** The same configuration trained twice on full data, one epoch each, one run with A and B swapped in training "for some tiny diversity". A single model scored about 0.880 on a local fold; the pair, with the swapped model inferred on swapped input, about 0.873.

**Inference, in their code.** The notebook loads `Gemma2Model` in bitsandbytes 8-bit with fp16 compute, sets `attn_logit_softcapping = None` directly on its config, and attaches the head from a separate `classification_head.pth`, pooling the last token. The most reusable piece is how it splits work over the two T4s. From the [notebook](https://www.kaggle.com/code/philippsinger/cool-crab-v44-rev-ff-sub/) (cell 7):

```python
def split_data_by_length(data, tokenizer, max_length, num_gpus):
    encoded = tokenizer(data['full_prompt'].tolist(), add_special_tokens=False, truncation=True, max_length=max_length, padding=False, return_tensors=None)
    lengths = [len(ids) for ids in encoded['input_ids']]
    
    sorted_indices = sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True)
    total_length = sum(lengths)
    target_length_per_gpu = total_length // num_gpus
    
    gpu_splits = [[] for _ in range(num_gpus)]
    current_lengths = [0] * num_gpus
    
    for idx in sorted_indices:
        target_gpu = min(range(num_gpus), key=lambda i: current_lengths[i])
        gpu_splits[target_gpu].append(idx)
        current_lengths[target_gpu] += lengths[idx]
    
    return gpu_splits
```

Tokenise everything once to get lengths, sort longest first, then give each row to whichever GPU has the fewest tokens so far: the classic greedy longest-processing-time rule. Attention cost grows faster than linearly with length, so splitting by row count would leave one card idle while the other finishes the long tail. (`target_length_per_gpu` is computed but never used.) Within each GPU, batches are formed under a token cap rather than a row count.

![Greedy longest-first balancing across the two T4s](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-29.webp)

Psi on quantisation: GPTQ was "much slower" and AWQ "even slower than BNB", plausibly because those formats speed up token-by-token decoding, while this task needs one forward pass per row. Two 8-bit models "can run easily ... even with 8k max context length. Our final sub takes 4k to be safe for the re-run." (The public notebook version uses 2,048, so it may not be the selected one.)

**Assessment.** The real gain is the pretraining stage, and the team's own variants show it is robust: loss form, data amount and settings barely mattered, any form of it "already helped". That robustness is what makes it transferable: before fine-tuning a classifier on a small noisy preference set, teach the backbone the shape of the task on a large clean one. It also explains why 3rd and 9th could get much of the same effect for free by starting from a published RLHFlow reward model. Two limits. The effect did not carry to the WSDM Cup that followed: a commenter reported 0.691 with and without pretraining there. And Danube had no answer to what 1st to 3rd added on top, more and better targets; fifth without pseudo-labels is the top 20's best evidence that reward pretraining alone carries most of what pseudo-labels gave others, but not all of it.

### 9th: Ebi, a second model instead of TTA, and a length gate

![Ebi's length gate: Llama-3 runs only on the short and long tails](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-13.webp)

Ebi worked solo and published only the [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527704), extended after the deadline with hyperparameters Chris Deotte asked for. There is no repository, notebook or model for this solution on his GitHub, Kaggle or Hugging Face profiles; what follows is everything the writeup and its comment thread contain.

**What he did.** Three models. Two were `gemma-2-9b-it` with LoRA on all linear layers (r=32, alpha=64, one epoch, lr 8e-5, linear schedule, no warm-up, global batch 16): one trained on the data as given and one on the same data with every row's responses swapped, a different seed, ensembled instead of running swap TTA. The third was Llama-3-8B initialised from **RLHFlow's pair-preference model** (r=128, alpha=128, lr 5e-5), chosen because it is "the pretrained weights of the reward model which allow two different model responses to be included in the prompt". Training was QLoRA on an **8-bit** base, not 4-bit.

**Data and input.** Kaggle train plus the 33k set, plus about **45k pseudo-labelled rows** from lmsys-chat-1m: English, non-redacted conversations, unique prompts, and two responses from different models per prompt, "only two ... to reduce the data volume while still including as many prompts as possible". The labels are soft ("probability", in his reply). The prompt is `<context>…<response_A>…<response_B>`, with only the final responses tagged; the context holds the earlier user turns and **only model A's** earlier answers. So swapping changes the context too: in the swapped copy, model B's history becomes the context, which he "hoped ... would create some variation". Truncation is from the left, 1,536 tokens in training and 1,792 at inference.

**The ladder** is the clearest A/B test in the competition ("LB refers to the one before the leak"):

| Step | Change | Old public | Private |
|---|---|---|---|
| 1 | One Gemma with swap TTA | 0.890 | |
| 2 | Instead of TTA, a second Gemma trained on swapped data | 0.887 | |
| 3 | Both Gemmas retrained with the 45k chat-1m pseudo-labels | 0.881 | 0.9859 |
| 4 | + Llama-3 pair-preference model, gated by length, no TTA | 0.881 | **0.9828** |

![Ebi's ladder: the public board stopped rewarding diversity, the private set did not](/imgs/blogs/kaggle-lmsys-chatbot-arena-solutions-30.webp)

**The length gate.** "It was difficult to infer two gemma2 models and one llama3 model", so **Llama-3 ran only on rows of at most 512 or at least 1,500 tokens**; middle-length rows got the Gemma pair alone. Inference merged the adapters into 8-bit weights (`merge_and_unload()`, "no decrease in score was observed") and sized batches by token length. His explanation of why 8-bit beat 4-bit for speed is worth keeping: with QLoRA weights are dequantised to 16-bit for the matmul either way, so 4-bit saves memory but not arithmetic, and 8-bit dequantisation is cheaper.

**Assessment.** Step 2 is the novel idea and it is cheap: a second model trained on mirrored data costs one extra training run and the same inference as TTA, yet beat TTA by 0.003, most likely because it adds seed diversity and context diversity that a mirrored pass through the *same* weights cannot. Step 3 matches 2nd and 3rd place's lesson at a tenth of their pseudo-label volume (0.006 for 45k rows). Step 4 is the instructive one: a reward-model member that scored 0.899 alone added nothing on the old public set and 0.003 on the private one. Diversity across model families helps on a distribution shift even when the in-distribution board says it does not; the gate is a pragmatic way to buy that diversity on the rows where the main models are weakest (very short battles, where little text separates the answers, and very long ones, where truncation bites). No compute or timing was published.

### The no-writeup ranks inside the top 10

Ranks 6 (whak), 7 (Qlora is all we need), 8 (Safari) and 10 (Ilya Novoselskiy) published nothing. We scanned all 292 forum topics, the [All Rank Solution index thread](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527865), every member's Kaggle notebooks, GitHub and Hugging Face profiles, and Chinese and Japanese web sources, and found no writeup, code or slides for any of them, or for 11th (LLMT), 12th (tq) or 14th (NHA). The only forum posts by any member of these teams are two by whak's tangtang1999, one titled ["Do not share your solution after deadline"](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/524181), posted during the leak dispute. Ilya Novoselskiy's climb from public 86 to private 10 is the largest inside the top ten, and unexplained.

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
| Weight averaging of separately started runs (only 1st's same-start folds worked) | 5th (Psi), 13th, 21st |
| GPTQ and AWQ for one-pass classification (slower than bitsandbytes 8-bit) | 5th |
| 4-bit inference where 8-bit fits (slower, not faster) | 3rd (regret), 9th |
| Pseudo-labels generated without TTA | 2nd ("my mistake") |

Eltayeb's number: setting every row whose out-of-fold loss was worse than uniform to one third would give CV 0.717, yet a 72B classifier could not spot those rows in advance.

## 11. Lessons that transfer

1. **Distil big into small when inference is capped.** Train the large model where compute is cheap, transfer its full distribution, and ship the small one. The student can beat its teachers (1st, CV 0.8672 versus 0.8748 and 0.876).
2. **Start from the closest pretrained task.** Reward models or a reward-pretraining stage beat chat starts by large margins: about 0.020 for Danube, and the Gemma reward model alone at about 0.895 for 3rd. Six of ten writeups did this.
3. **Symmetry is free data.** Swap A and B in training (original and mirror in the same optimizer step, -0.003 for 2nd), at inference (about 0.007 for 3rd), or by training a second model on mirrored data (-0.003 against TTA for 9th). Ten of ten used it.
4. **Pseudo-label at scale, from the right distribution.** 240k to 500k self-generated pairs drove 2nd and 3rd; 1.6M pairs of GPT-4-ranked data still finished 13th. Arena-like prompts mattered more than volume.
5. **Decide what to throw away.** Keep the end of the conversation (16th: 0.005), or budget tokens per field (4th). Five of ten writeups say so explicitly.
6. **Trust CV when the board is compromised.** The 13th team put the lesson in its name: "which trusted CV".

The next competition in this track, the [WSDM Cup multilingual arena](/blog/machine-learning/learn-from-kaggle/kaggle-wsdm-cup-multilingual-arena-solutions), reran the question with a binary, multilingual target; its winners built directly on the LMSYS 1st and 2nd place recipes, and both sayoulala and Raja Biswas came back. Background: [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work).

## 12. References

Ranks and private scores come from the competition's final private leaderboard; every method detail comes from the team's own writeup, comment replies, repository or notebook as linked here.

**Competition**

- [Overview](https://www.kaggle.com/competitions/lmsys-chatbot-arena)
- [All Rank Solution index thread](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527865)
- [External data thread](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/499756)
- ["Do not share your solution after deadline"](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/524181)
- [Leak thread](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/524079)
- [Second leak thread](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/524374)
- [Third leak thread](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/524356)
- [Failed experiments, 19th](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527651)
- [17th member's thread](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/523527)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | BlackPearl (sayoulala) | [discussion](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527629) | [repo](https://github.com/shyoulala/LMSYS_BlackPearl) | [Nebius review](https://nebius.com/blog/posts/chatbot-arena-competition-review) |
| 2nd | [Rist] pref | [discussion](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527685) | [repo](https://github.com/tascj/kaggle-lmsys-chatbot-arena) · [notebook](https://www.kaggle.com/code/tascj0/lmsys-0805/notebook?scriptVersionId=191245382) | |
| 3rd | In The Arena | [discussion](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527766) | [Mark's repo](https://github.com/mtenenholtz/lmsys-chatbot-arena-solution) · [Raja's repo](https://github.com/rbiswasfc/lmsys-arena) · [notebook](https://www.kaggle.com/code/conjuring92/lmsys-3rd-place-submission) | |
| 4th | CAST | [discussion](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/529067) | [repo](https://github.com/DaoyuanLi2816/Kaggle-4th-Place-Solution-LMSYS-Chatbot-Arena-Human-Preference-Predictions) | |
| 5th | Team Danube | [discussion](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527669) | [notebook](https://www.kaggle.com/code/philippsinger/cool-crab-v44-rev-ff-sub/) | [H2O LLM Studio](https://github.com/h2oai/h2o-llmstudio) |
| 9th | Ebi | [discussion](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527704) | none published | |
| 13th | gpt2-chatbot-which-trusted-cv | [discussion](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/540876) | none published | |
| 16th | Chris Deotte | [discussion](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527596) | [training notebook](https://www.kaggle.com/code/cdeotte/16th-place-train-1-of-3) | |
| 18th | Shelton | [discussion](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527595) | [inference notebook](https://www.kaggle.com/code/faykudbq/18th-inference-gemma2-max-length-2100-tta) | |
| 19th | MRIC | [discussion](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/528288) | [weights](https://huggingface.co/RoschildRui/LMSYS_Gemma2_QLoRA_ft) | |
| 21st | Valentin Werner and team | [discussion](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527627) | | |
| 22nd | Ray777 and team | [discussion](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527673) | | [arXiv 2406.10216](https://arxiv.org/abs/2406.10216) |
| 26th | Qiwen Shi and team | [discussion](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527591) | [training notebook](https://www.kaggle.com/code/tianhao0814/26th-training-gemma-2-9b-4-bit-qlora-fine-tuning) · [inference notebook](https://www.kaggle.com/code/tianhao0814/26th-inference-gemma-2-9b-2-model-tta) | |
| 156th | Takamichi Toda | [discussion](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527938) | | |
| 235th | SeshuRaju | [discussion](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/524413) | | |

**Code and earlier work**

- [Full-swap dataset, 2nd](https://github.com/tascj/kaggle-lmsys-chatbot-arena/blob/83cd93d50b9283c18711e8c63e4e1c6399c7b9ce/human_pref/data/dataset.py#L33-L50)
- [Training loop, 2nd](https://github.com/tascj/kaggle-lmsys-chatbot-arena/blob/83cd93d50b9283c18711e8c63e4e1c6399c7b9ce/main.py#L153-L173)
- [Kahan AnyPrecisionAdamW, 2nd](https://github.com/tascj/kaggle-lmsys-chatbot-arena/blob/83cd93d50b9283c18711e8c63e4e1c6399c7b9ce/human_pref/anyprecision_optimizer.py#L165-L175)
- [vLLM generation script, 3rd](https://github.com/mtenenholtz/lmsys-chatbot-arena-solution/blob/b306b92cd07fe3b759d13001602842b273086004/scripts/vllm_generate.py#L125-L150)
- [Pseudo-label training script, 3rd](https://github.com/mtenenholtz/lmsys-chatbot-arena-solution/blob/b306b92cd07fe3b759d13001602842b273086004/llm_train_pseudo.py#L72-L98)
- [QLoRA and softcap switch, 3rd](https://github.com/mtenenholtz/lmsys-chatbot-arena-solution/blob/b306b92cd07fe3b759d13001602842b273086004/llm_qlora.py#L227-L258)
- [Turn and text truncation, 3rd](https://github.com/rbiswasfc/lmsys-arena/blob/4007b8dfdb4c19899252962ff7f690e5f7038c86/code/r_gemma/lmsys_dataset.py#L27-L33)
- [Round-budget truncation, 4th](https://github.com/DaoyuanLi2816/Kaggle-4th-Place-Solution-LMSYS-Chatbot-Arena-Human-Preference-Predictions/blob/f4d2a3fbd0497e28673010787612d3dac04e7668/competition/1.train.py#L163-L187)
- [FsfairX Gemma-2 reward model](https://huggingface.co/sfairXC/FsfairX-Gemma2-RM-v0.1)
- [RLHFlow pair-preference model](https://huggingface.co/RLHFlow/pair-preference-model-LLaMA3-8B)
- [emiz6413 Gemma-2 9B QLoRA notebook](https://www.kaggle.com/code/emiz6413/training-gemma-2-9b-4-bit-qlora-fine-tuning)

**Papers**

- [RLHF Workflow (Dong et al., 2024)](https://arxiv.org/abs/2405.07863)

**Related posts on this blog**

- [Knowledge distillation fundamentals](/blog/machine-learning/edge-ai/knowledge-distillation-fundamentals)
- [Distillation in LLMs](/blog/machine-learning/large-language-model/distillation-in-llm)
- [GPTQ and AWQ](/blog/machine-learning/edge-ai/llm-quantization-weight-only-gptq-awq)
- [Reward modeling from human preferences](/blog/machine-learning/reinforcement-learning/reward-modeling-from-human-preferences)
- [Debugging LoRA and PEFT](/blog/machine-learning/debugging-training/debugging-lora-and-peft)
- [WSDM Cup multilingual arena](/blog/machine-learning/learn-from-kaggle/kaggle-wsdm-cup-multilingual-arena-solutions)
- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
