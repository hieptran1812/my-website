---
title: "Jigsaw Agile Community Rules on Kaggle: how the top 20 turned the test set's own examples into a training set"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "A synthesis of the top-20 Jigsaw Agile Community Rules solutions: why every winner fine-tuned a LoRA inside the 12-hour notebook on the labelled examples shipped in test.csv, how one Yes/No logit became a classifier, why per-rule AUC rewards rank normalisation, and why 0.00317 separated 1st from 20th."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "text-classification", "content-moderation", "test-time-training", "lora", "unsloth", "auc", "ensembling", "pseudo-labeling"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 130
---

> **TL;DR.** Winner: **Guanshuo Xu, solo, private AUC 0.92930**, also 1st on the public leaderboard (best public 0.93476 over 267 submissions; the selected blend scored 0.9344 public). Decisive lever: **test-time compute**, in its training form. Every row of the hidden test file carried two labelled comments that broke its rule and two that did not, so the test file was also a training set for rules nobody had seen. Every top solution fine-tuned 7B to 14B instruct models with LoRA *inside* the 12-hour submission notebook on those examples, then read the probability of a violation from one next-token logit. Xu's edge was craft: loss on the Yes/No token only, log-odds over answer-token variants, per-rule rank normalisation, six models, each 14B run on its own 16 GB T4. The lesson: when the test set ships labelled examples, the examples are the model. What separated the top 8 from ranks 9 to 20 was fitting a 13B to 14B model onto a T4 and running two queues in parallel.

![The five-lever strip with Test-time compute lit as decisive and Data and Metric insight half-lit](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-1.webp)

The strip is the series' mental model: five places a Kaggle LLM competition can be won. Jigsaw Agile Community Rules was won on **test-time compute**, though not the sampling-and-voting kind that decided the [AIMO competitions](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-1-solutions). The extra compute at test time was *training*: a LoRA fitted on each hidden rule's labelled examples during the submission run, the idea that also powered the [ARC Prize 2024](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2024-solutions). **Data** is half-lit because two cheap cleaning steps (drop the subreddit column, vote away conflicting labels) recur in the winning writeups. **Metric insight** is half-lit because the metric averages AUC per rule, which rewards normalising scores within a rule before blending.

The competition ran from 2025-07-23 to 2025-10-23, hosted by Jigsaw and Conversation AI, with 2,445 teams and USD 100,000 in prizes (35k, 25k, 15k, then 5k each for 4th to 8th). If the notebook format is new to you, start with [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work).

## 1. The task in 60 seconds

A Reddit moderator writes a rule ("no advertising"), and a comment arrives. Does the comment break the rule? Your model outputs a probability. The twist: training covers two rules, and the hidden test set asks about rules you have never seen.

![The notebook budget: two 16 GB T4s, 12 hours, internet off, about 55,000 rows split 30:70, 2 rules in train and 6 in test](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-18.webp)

It is a code competition: your notebook runs on **two NVIDIA T4s** with 16 GB each, at most **12 hours**, **internet off**. Public external models were allowed, so you could bring Qwen3-14B weights as a dataset, but not call an API. The official pages give no test row count; 8th place described the public share as "29% of 55k rows", so about **55,000 rows**, split **30:70** public to private. The 1st-place writeup says the host confirmed the split was random, which is why most top teams trusted the public leaderboard.

The training file has only **2 rules**. The test file has **6**, 4 of them unseen. A model fitted on train.csv alone would judge "no medical advice" having only seen advertising and legal-advice violations.

![An illustrative test row: comment body, rule, a struck-through subreddit, two positive and two negative example comments, and arrows peeling the four examples into a stack of training rows](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-3.webp)

Each row has a `body`, a `rule`, a `subreddit`, and four more columns: `positive_example_1`, `positive_example_2`, `negative_example_1`, `negative_example_2`, labelled comments that do and do not violate *this rule*. The host meant them as few-shot context. The row in the figure is invented; the shape is real.

So every test row carries four labelled comments for its rule. Deduplicated, that is a training set per hidden rule, sitting in the file your notebook receives at submission time. Early on, neibyr posted a notebook, "LB 0.878 train on test data", that fine-tuned a 0.5B Qwen2.5 on exactly those examples, and asked in the forum whether that was a rule grey area. It stayed legal and became the foundation of every winning solution.

Labels were noisy. The same (body, rule) pair sometimes appears with both labels, and a forum thread by Psi (Philipp Singer, whose team PPD finished 16th) asked whether the labelling was synthetic, since labels in the 2-million-comment source corpus felt random.

## 2. The metric, with a worked toy score

The metric is **column-averaged AUC**: ROC AUC per rule, then the plain mean.

$$
\text{Score} = \frac{1}{R}\sum_{r=1}^{R} \text{AUC}_r, \qquad
\text{AUC}_r = \frac{1}{|P_r|\,|N_r|}\sum_{p \in P_r}\sum_{n \in N_r} \mathbb{1}[s_p > s_n] + \tfrac{1}{2}\,\mathbb{1}[s_p = s_n]
$$

$P_r$ and $N_r$ are the violating and clean comments under rule $r$, and $s$ is your score. AUC is the fraction of (violator, clean) pairs you order correctly. Two consequences follow. Only the *order* within a rule matters, so any monotone transform of one rule's scores leaves its AUC unchanged. And scores are never compared *across* rules.

![Two number lines, one per rule: advertising scores perfectly ordered for AUC 1.000, spoilers with one mis-ordered pair for AUC 0.750, mean 0.875, versus a pooled AUC of 0.688](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-4.webp)

The toy: eight comments, two rules, two violators and two clean comments each.

```python
# Illustrative toy, NOT any team's code: column-averaged (per-rule) AUC.
from itertools import product

def auc(labels, scores):
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p, n in product(pos, neg))
    return wins / (len(pos) * len(neg))

rows = [  # (rule, label, score)
    ("advertising", 1, 0.95), ("advertising", 1, 0.80),
    ("advertising", 0, 0.70), ("advertising", 0, 0.40),
    ("spoilers",    1, 0.35), ("spoilers",    1, 0.10),
    ("spoilers",    0, 0.20), ("spoilers",    0, 0.05),
]
rules = sorted({r for r, _, _ in rows})
per_rule = {}
for r in rules:
    ys = [y for rr, y, _ in rows if rr == r]
    ss = [s for rr, _, s in rows if rr == r]
    per_rule[r] = auc(ys, ss)
    print(f"AUC[{r}] = {per_rule[r]:.3f}")
print(f"column-averaged AUC = {sum(per_rule.values()) / len(rules):.3f}")
print(f"pooled (global) AUC = {auc([y for _, y, _ in rows], [s for _, _, s in rows]):.3f}")
```

```console
AUC[advertising] = 1.000
AUC[spoilers] = 0.750
column-averaged AUC = 0.875
pooled (global) AUC = 0.688
```

Under "advertising" both violators (0.95, 0.80) sit above both clean comments (0.70, 0.40): 4 of 4. Under "spoilers" the violator at 0.10 sits below the clean comment at 0.20: 3 of 4. The mean is 0.875. Pooled into one AUC the same scores give 11 of 16 = 0.688, because every spoiler is scored below every advertising comment, and the competition metric does not care. That is why writeups talk about **per-rule rank normalisation**: when you average two models, one whose scores for a rule are squeezed into a narrow band barely moves that rule's ordering. Within-rule ranks scaled to [0, 1] give every model an equal say in every rule. Whether that helped is one of the competition's disagreements (section 9).

The winner beat 2nd by **0.00007** AUC and 20th by **0.00317**: a handful of pair orderings out of millions.

## 3. What made it hard

**Unseen rules.** Offline fine-tuning can teach "judge a comment against a rule" in general, but the 4 hidden rules could only be learned from examples that existed only inside the submission run. Training had to happen in the notebook, within 12 hours, on two T4s. That turns a modelling competition into a systems competition: how big a model can you fine-tune *and* run over 55,000 rows before the clock runs out?

**The T4.** 16 GB and no bfloat16; 12th place reported public notebooks running bf16 on T4 about 6 times slower. A 14B model meant 4-bit weights and LoRA, in practice [Unsloth](/blog/machine-learning/open-source-library/unsloth-vram-budget-and-export). The top writeups read like ops runbooks: one model per GPU, length-sorted inference, memory headroom because identical reruns crashed.

**Noise.** Chris Deotte asked whether 0.931 public was a ceiling, since the leaderboard sat there for weeks. 4th place measured about **0.002 AUC** of seed noise from the dataloader seed alone. The whole top 20 sits inside 0.00317.

![Dumbbell chart of public versus private rank for the private top 20: Guanshuo Xu held 1st, team ^^ rose from 6 to 2, YF rose from 29 to 18, next gen VNG warriors fell from 8 to 14](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-5.webp)

Yet the shake-up was mild. Public ranks 1 to 5 finished private 1, 5, 4, 8 and 3. With a random 30:70 split of about 55,000 rows, the public leaderboard was a decent validation set. The biggest riser, YF from public 29th to private 18th, built its own leak-free local validation.

## 4. The top-20 scorecard

Private leaderboard order from Kaggle's leaderboard API. "Move" is public rank minus private rank (positive = rose). 15 of 20 published a writeup; with 11 more below the top 20, **26 writeups found, all covered**.

| Rank | Team | Private AUC | Public rank (move) | Key idea | Source |
|---|---|---|---|---|---|
| 1 | Guanshuo Xu | 0.92930 | 1 (0) | Six in-notebook LoRAs, answer-token loss, per-rule rank blend | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613305) |
| 2 | ^^ | 0.92923 | 6 (+4) | Majority-vote label cleaning, four 4-bit LoRAs | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/614279) |
| 3 | Sergio Manuel Papadakis | 0.92871 | 5 (+2) | Pretrained LoRA init, LLM embeddings into per-rule LightGBM/SVC | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613324) |
| 4 | Dream Team | 0.92860 | 3 (-1) | SALSA, soft labels, uncertainty pseudo-labels | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613473) |
| 5 | Flash | 0.92855 | 2 (-3) | Seven-component stack: LLMs, NLI, embedders, triplet retrieval | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613421) |
| 6 | ducnh279 | 0.92781 | 12 (+6) | Deep Mutual Learning of three Qwen3 peers | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613150) |
| 7 | ktr | 0.92760 | 9 (+2) | Safety-tuned backbones, ShieldGemma-9B best | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613215) |
| 8 | Reddit comment moderators | 0.92759 | 4 (-4) | Qwen3-14B x3 + Llama2-13B + triplet retriever, multi-seed configs | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613195) |
| 9 | lllleeeo + mango | 0.92747 | 7 (-2) | Small TTT LLMs + encoders + triplet retrieval | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613185) |
| 10 | Nikita Babych | 0.92745 | 13 (+3) | unknown | no writeup |
| 11 | takaito / Muj!rush! / yukko08 / S4nkurero | 0.92734 | 18 (+7) | Online BERT + SentenceBERT + 3B/4B LLMs, example TTA | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613506) |
| 12 | losingself | 0.92702 | 16 (+4) | Used the source corpus, distilled into DeBERTa, 3-way rank blend | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613096) |
| 13 | ISE@JNU-1 | 0.92698 | 10 (-3) | Cross-rule negatives as augmentation | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613265) |
| 14 | next gen VNG warriors | 0.92678 | 8 (-6) | unknown | no writeup |
| 15 | hasibirok0 / kfsky / Kinosuke | 0.92657 | 15 (0) | Seven-model blend, synthetic rows, compliance prompt | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613611) |
| 16 | PPD | 0.92633 | 25 (+9) | unknown | no writeup |
| 17 | Ebi | 0.92625 | 11 (-6) | Qwen3-32B paraphrases inside the run | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613071) |
| 18 | YF | 0.92617 | 29 (+11) | Multiple-choice pre-task, leak-free local CV | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/617588) |
| 19 | Fidel Escalona | 0.92613 | 23 (+4) | unknown | no writeup |
| 20 | Artem Silevich | 0.92613 | 27 (+7) | unknown | no writeup |

Ebi's post is titled "18th Solution (public 11th)", but the API ranks the team 17th; this post uses the API rank. Ranks 19 and 20 tie.

## 5. The top-20 landscape

![Technique matrix: fifteen techniques against the top 20, five no-writeup columns shaded, with a count out of 15 per row, from training on test examples at 15 down to LLM-written data at 2](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-34.webp)

The matrix covers the 15 teams with writeups, read together with their published notebooks: where a writeup is silent, the submission code decides. Filled means in the final solution, empty means not used or dropped, "?" means neither source says. The "?" cells make a few counts floors rather than exact numbers.

**Table stakes:**

- **Train on the test set's labelled examples:** 15 of 15. The 17th-place writeup does not say where its rows came from, but its [submission notebook](https://www.kaggle.com/code/ebinan92/18th-solution/notebook?scriptVersionId=270004249) melts the four example columns of test.csv like everyone else.
- **A Qwen3 model in the final blend:** 14 of 15; only 12th, built on a distilled DeBERTa, did without.
- **One next-token Yes/No readout:** 11 of 15. 3rd fed LLM embeddings to per-rule LightGBM and SVC heads, 6th trained a fresh two-way linear head on its mutual-learning peers, and 8th used a classification head.
- **Drop subreddit:** 13 of 15. Eight writeups say so (1st to 5th, 7th, 9th, 18th), and the published prompts or code of 6th, 8th, 12th, 13th and 17th leave it out too. 15th kept it; 11th does not say.
- **Deduplicate rows:** 14 of 15, in the writeup or in the code; 11th does not say.
- **Resolve conflicting labels:** only 6 of 15 go further than dropping duplicates. 2nd, 7th and 8th take a majority vote, 4th and 12th train on the mean label, and 18th drops comments that appear with both labels. The other teams either keep both copies (1st, 5th, 17th) or keep whichever row comes first.

**What separated the top 8: model size, engineered into the budget.** Fine-tuning a 13B or larger LLM appears in 9 of 15 writeups: every one of ranks 1 to 8, then only 17th. Ranks 9, 11, 12, 13, 15 and 18 topped out at 3B to 8B, and all of them except 18th leaned on encoders; 11th said anything above 4B was too slow at inference. 5th is the asterisk: its largest *test-time-trained* models were 8B, and its Qwen2.5-32B was trained offline on the official data only.

## 6. The winning solution, explained

Guanshuo Xu worked solo and finished 1st on both leaderboards: private **0.92930**, and a best public submission of **0.93476**, out of 267 submissions ([leaderboard](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/leaderboard)). His [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613305) is short. The real detail is in his public notebook [wowfattie/1st-place-code](https://www.kaggle.com/code/wowfattie/1st-place-code) (Apache 2.0, last run at the deadline on 2x T4, internet off), which is almost certainly the code behind the writeup's own link, [notebookc4e4a9206d](https://www.kaggle.com/code/wowfattie/notebookc4e4a9206d), which is no longer public. That identity is our inference: same author, same date, same six models. Everything below quotes one of those three sources or the comment thread under the writeup.

Almost every choice is a small, measured change to one public notebook, neibyr's [LB 0.878 "Train on Test data?!" Qwen2.5-0.5B](https://www.kaggle.com/code/neibyr/lb-0-878-train-on-test-data-qwen2-5-0-5b). Section 6.7 lists the changes side by side.

### 6.1 Validation: the public leaderboard

His first decision: **validation = public leaderboard**. His reasons, from the writeup: the host said the public/private split is random, so the public score is an unbiased estimate of the private one; the public share is about 30% of a large test set, so its variance is low; and a local CV would need realistic comments for the 4 new rules, "a nontrivial task". "All models were finetuned online and validated using the public LB." Each experiment therefore cost a full submission run, but measured exactly what would be scored.

**Assessment.** This was a bet on the split being random, and it paid: his selected submission scored 0.9344 public and 0.9293 private, a drop of 0.0051, about the same as every one of his single models (0.0036 to 0.0060). The leaderboard was a calibrated ruler, just offset. The cost is iteration speed: hours per experiment, and a public score that is itself noisy at the 0.002 level, so he could only trust changes larger than that. Team ^^ (2nd) went the other way with local CV over 3 seeds, because their public scores swung and identical notebooks crashed; the two strategies finished 0.00007 apart, so neither is proven better.

### 6.2 Data: the test examples, minus the subreddit

From neibyr's notebook, each test row's four example columns become (comment, rule, label) training rows alongside the train set. Two changes in the writeup: each LLM's **native chat template**, and **the subreddit column removed before deduplication**: "including it can create unnecessary duplicates across different subreddits. The performance improvement is significant after this change!" No number is attached to "significant".

The data build, from the `train_qwen3_14b.py` cell of [wowfattie/1st-place-code](https://www.kaggle.com/code/wowfattie/1st-place-code) (Apache 2.0, reused with attribution), lightly trimmed:

```python
    base = train_dataset[["body", "rule", "rule_violation"]].copy()
    base["source"] = "train"
    flatten.append(base)

    for violation_type in ["positive", "negative"]:
        for i in range(1, 3):
            col = f"{violation_type}_example_{i}"
            sub_dataset = test_dataset[[col, "rule"]].copy()
            sub_dataset = sub_dataset.rename(columns={col: "body"})
            sub_dataset["rule_violation"] = 1 if violation_type == "positive" else 0
            sub_dataset["source"] = "test_examples"
            flatten.append(sub_dataset)

    # combine & dedupe first (so oversampling isn't undone)
    dataframe = pd.concat(flatten, axis=0, ignore_index=True)
    dataframe = dataframe.drop_duplicates(ignore_index=True)

    # upsample test_examples to appear 3x total (add two extra copies)
    test_rows = dataframe[dataframe["source"] == "test_examples"]
    if not test_rows.empty:
        dataframe = pd.concat([dataframe, test_rows], axis=0, ignore_index=True)
```

- **Line 1:** the train rows keep only `body`, `rule` and the label. The subreddit never enters the frame, so it is gone from the dedup key *and* from the prompt (neibyr's prompt had an `r/{subreddit} rule:` line).
- **Lines 5 to 12:** each of the four example columns is renamed to `body` and given its label by column name: positives 1, negatives 0, tagged `source="test_examples"`.
- **Line 16:** `drop_duplicates()` with no subset, so the key is all four columns: (body, rule, rule_violation, source). A test example repeated on hundreds of rows of the same rule collapses to one row. Two things do *not* collapse: the same comment with opposite labels (both survive, there is no vote), and the same comment arriving once from train and once from the examples.
- **Lines 18 to 21:** the example rows are appended **once** more. The comment says "3x total (add two extra copies)"; the code adds one copy, so examples appear twice. That matches Xu's own answer to Chris Deotte in the thread: "each model finetuned on 200% test + 100% train data". The frame is then shuffled with seed 1001 and the `source` column dropped.

![A Qwen3 chat-formatted training sample with every token greyed out as masked except the single Yes answer token, which is highlighted as the only token with loss](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-19.webp)

Every row then becomes a three-turn chat: a system line, "Reddit moderation: Does the comment violate the rule? Answer 'Yes' or 'No' only."; a user turn, `Comment: {body}\n\nrule: {rule}`; and an assistant turn holding just `Yes` or `No`. Look at the figure for which tokens carry loss: of a sample of up to 256 tokens, only one, the answer, is coloured.

**Assessment.** Dropping the subreddit is the cheapest change in the whole solution and probably among the largest, though Xu published no number for it. It works on two levels. In the dedup key, keeping subreddit lets one popular example survive as dozens of copies and quietly reweights the training set toward whatever examples the host reused most. In the prompt, a subreddit is a shortcut that cannot transfer to a rule never seen in training. Thirteen of the fifteen top-20 teams with writeups dropped it. Where Xu stopped short is label noise: conflicting duplicates stay in, while team ^^ (2nd) resolved them by majority vote and Dream Team (4th) turned them into soft targets. That is a gap he left open, and the fact that he still won says the noise was tolerable at one epoch.

### 6.3 Loss on one token

![Loss on the Yes token only, then Yes-variant and No-variant logits merged into P(yes) and a per-rule rank blend](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-7.webp)

A chat-formatted example is hundreds of tokens, and chat templates wrap the answer in extra tokens: Qwen3 with thinking disabled puts an empty `<think>\n\n</think>\n\n` block before it, and every template appends an end-of-turn marker after it. neibyr's baseline already used TRL's `completion_only_loss=True`, so it did not train on the prompt; but its "completion" still included whatever template tokens surround the answer. Xu **cut the loss down to the single Yes/No token**. His reason in the writeup: the surrounding tokens "can slow down training", and removing them "standardizes the training behavior across different models, leading to more consistent convergence speeds and allowing me to use a single set of hyperparameters across models".

The code, same cell and licence, with the trainer construction elided:

```python
def build_text_dataset(tokenizer, conv_dataset: Dataset):
    # Convert conversations -> single 'text' string via chat template.
    def formatting_prompts_func(examples):
        convos = examples["conversations"]
        texts = [
            tokenizer.apply_chat_template(
                conv, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )[:-11]
            for conv in convos
        ]
        return {"text": texts}
    return conv_dataset.map(
        formatting_prompts_func,
        batched=True,
        remove_columns=conv_dataset.column_names,
    )
...
    # Only compute loss over assistant spans (our "Yes"/"No")
    trainer = train_on_responses_only(
        trainer,
        instruction_part = "<|im_start|>user",
        response_part = "<think>\n\n</think>\n\n",
    )
```

- **Lines 6 to 7:** the model's own template renders the whole conversation as text; `enable_thinking=False` makes Qwen3 emit the empty think block instead of expecting reasoning.
- **Line 8, `[:-11]`:** slices the last 11 characters off the string. For Qwen the tail is `<|im_end|>` plus a newline, exactly 11 characters, so the end-of-turn tokens never reach the tokenizer. The Llama and Phi scripts slice `[:-10]` for their own end markers. This one slice is the whole trick: with nothing after the answer, there is nothing after it to train on.
- **Lines 18 to 22:** Unsloth's `train_on_responses_only` sets the label to -100 (ignored) for everything up to and including `response_part`. For Qwen3-14B and Qwen3-8B that marker is the empty think block; for Qwen2.5-14B and Qwen3-4B-Instruct-2507 it is `<|im_start|>assistant\n`; for Llama it is the Llama assistant header. What remains after the marker is one token, `Yes` or `No`.

Training then runs through TRL's `SFTTrainer` with `max_seq_length=256`, no packing, and `DataCollatorForSeq2Seq`. The tokenizer truncates from the left, and since the prompt ends with the rule and the answer, a long comment loses its opening words, never the question.

**Assessment.** On a binary task the single-token loss is the gradient you actually want: every update moves the one logit pair you will read at inference. Its second benefit is the one Xu stressed and the one that mattered for a solo competitor: one hyperparameter set for five LLMs, so each new backbone was one submission, not a tuning campaign. 3rd place did the same thing with a different tool, `DataCollatorForCompletionOnlyLM` on the answer after "Violation:"; Dream Team (4th) read "0"/"1" with a loss over just those two logits. Nobody published an on/off ablation, so its share of the score is unknown; its share of the *schedule* is clear, since Xu listed it first among his speed wins. For real moderation work this transfers directly: if a model's job is one label, train one token.

### 6.4 Read a classifier out of one logit

At inference he never calls `generate()`. One `forward()` pass gives the logits at the answer position. A model may put its "yes" mass on `Yes`, `yes` or `True`, so he pools a set of Yes-variant tokens against a set of No-variant tokens. The writeup says "sigmoid of log-odds of Yes_ids vs No_ids", and the code (below) confirms exactly this formula, with each set pooled by logsumexp:

$$
P(\text{yes}) = \sigma\!\Big(\log\!\sum_{t \in \mathcal{Y}} e^{z_t} \;-\; \log\!\sum_{t \in \mathcal{N}} e^{z_t}\Big)
$$

with $\mathcal{Y}$ = {Yes, YES, Y, yes, True} and $\mathcal{N}$ = {No, NO, N, no, False}, plus space-prefixed forms, and $z_t$ the logit of token $t$. He picked the variants "by local experiments outputting the most frequent topK predicted tokens". Inputs are sorted by length to cut padding.

```python
# Illustrative toy, NOT the 1st-place code: Yes/No readout from one next-token logit vector.
import math

def lse(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))

# Pretend logits at the answer position for the variant tokens (invented numbers).
logits = {"Yes": 3.1, "YES": 0.4, "Y": -0.2, "yes": 1.0, "True": -1.5,
          "No": 2.2, "NO": -0.3, "N": -0.9, "no": 0.6, "False": -2.0}
yes = [logits[t] for t in ("Yes", "YES", "Y", "yes", "True")]
no = [logits[t] for t in ("No", "NO", "N", "no", "False")]
p_yes = 1 / (1 + math.exp(-(lse(yes) - lse(no))))
p_plain = 1 / (1 + math.exp(-(logits["Yes"] - logits["No"])))
print(f"LSE(yes)={lse(yes):.3f}  LSE(no)={lse(no):.3f}")
print(f"P(yes), variant sets   = {p_yes:.3f}")
print(f"P(yes), Yes vs No only = {p_plain:.3f}")
```

```console
LSE(yes)=3.312  LSE(no)=2.496
P(yes), variant sets   = 0.694
P(yes), Yes vs No only = 0.711
```

Here the variant sets move the probability from 0.711 to 0.694 because "no" spread its mass over `no` and `NO`. After a fine-tune on `Yes` and `No`, variants carry little mass; the sum is insurance. AUC needs a continuous score, not a greedy-decoded label.

The real readout, from the same cell (Apache 2.0), docstring trimmed and the arrow in one comment written in ASCII:

```python
POSITIVE_VARIANTS = ["Yes", "YES", "Y", "yes", "True"]
NEGATIVE_VARIANTS = ["No",  "NO",  "N", "no",  "False"]
def _first_token_ids(tok, txt_or_texts) -> List[int]:
    texts = [txt_or_texts] if isinstance(txt_or_texts, str) else list(txt_or_texts)
    s = set()
    for t in texts:
        for t2 in (t, " " + t):
            ids = tok.encode(t2, add_special_tokens=False)
            if ids:
                s.add(ids[0])
    return sorted(s)
...
        out = model(**enc, use_cache=True)            # <- single forward pass
        step_scores = out.logits[:, -1, :]
        sel = step_scores[:, tgt_ids]
        logp = torch.log_softmax(sel.to(torch.float32), dim=-1)

        y_logp = (torch.logsumexp(logp[:, yes_idx], dim=-1)
                  if yes_idx else torch.full((sel.size(0),), -1e9, device=sel.device))
        n_logp = (torch.logsumexp(logp[:,  no_idx], dim=-1)
                  if no_idx  else torch.full((sel.size(0),), -1e9, device=sel.device))
        p_yes  = torch.softmax(torch.stack([y_logp, n_logp], dim=-1), dim=-1)[:, 0]
```

- **Lines 1 to 2:** five spellings per side. `Y`/`N` and `True`/`False` are there because, before fine-tuning settles, a model hedges across them.
- **Lines 3 to 11:** each word is encoded both bare and with a leading space (`" Yes"` is a different token from `"Yes"` in most BPE vocabularies), and only the *first* token id is kept. The result is a deduplicated id list per side, built once per tokenizer, which is why one script works across Qwen, Llama and Phi vocabularies.
- **Line 13:** one forward pass over the batch; no sampling loop.
- **Line 14:** `[:, -1, :]` takes the logits at the last position. This only works because inputs are **left-padded** (the `_encode_batch` helper writes tokens into the rightmost slots and builds explicit `position_ids`), so the last position is the answer slot for every row.
- **Lines 15 to 16:** keep only the variant columns and log-softmax them in float32 for numerical stability, since the T4 runs the model in fp16.
- **Lines 18 to 21:** logsumexp pools each side into one log-probability; the `-1e9` fallback covers a tokenizer that has no id for a side.
- **Line 22:** a 2-way softmax over [LSE yes, LSE no], which is exactly $\sigma(\text{LSE}_{yes} - \text{LSE}_{no})$; the log-softmax normaliser from line 16 cancels.

**Assessment.** The readout itself is standard by now: 11 of the 15 top-20 teams with writeups read one next-token Yes/No logit. Xu's two additions are small. The variant pooling is insurance, worth little after a fine-tune that trains `Yes`/`No` hard. The engineering is the part that mattered: forward-only, length-sorted, batch 4 for the 14B models up to 16 for Qwen3-4B. Asked why he skipped vLLM, which 3rd, 4th and 5th all used, he answered that he only needs the logits of the last token, the prompts are short, and on one GPU per model "I don't think there is benefit using vllm". That is right for this shape: vLLM earns its keep on long generations and prefix sharing, and Dream Team did exploit prefix caching by grouping rows by rule, but a single 256-to-512-token forward pass has little to gain.

### 6.5 Six models, ranked per rule

![Dot chart of public and private AUC for the winner's six models and the weighted ensemble, from Ettin-400M at 0.8944 private to Qwen3-14B at 0.9239 and the ensemble at 0.9293](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-8.webp)

Per-model scores, exactly as published in the [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613305), with the drop column computed by us:

| Model | Public LB | Private LB | Public minus private |
| --- | --- | --- | --- |
| Qwen3-14B | 0.9297 | 0.9239 | 0.0058 |
| Qwen2.5-14B | 0.9287 | 0.9232 | 0.0055 |
| Qwen3-8B | 0.9272 | 0.9236 | 0.0036 |
| Qwen3-4B-Instruct-2507 | 0.9258 | 0.9198 | 0.0060 |
| Llama-3.1-8B | 0.9257 | 0.9202 | 0.0055 |
| Ettin-400M | 0.8991 | 0.8944 | 0.0047 |
| **Ensemble** | **0.9344** | **0.9293** | 0.0051 |

What the table says:

- **Size carries the gain, within noise at the top.** The two 14B models lead on public, but on private Qwen3-8B (0.9236) sits between them and Qwen3-14B (0.9239), a 0.0003 gap well inside the ~0.002 seed noise. The clear step is from 8B and 14B down to 4B: Qwen3-4B and Llama-3.1-8B trail Qwen3-14B by about 0.004 on both splits. In the thread Xu added that "no matter how hard I try, the best Qwen3-4b can achieve is 0.925", which matches the table.
- **Qwen3 beat other families** at equal size: Qwen3-8B over Llama-3.1-8B by 0.0015 public and 0.0034 private.
- **The blend is the biggest single step.** +0.0047 public and +0.0054 private over the best single model, two to three times the seed noise.
- **Ettin is a diversity term.** It sits 0.03 below the LLMs; Xu said both Ettin and ModernBERT beat DeBERTa for him, "but I didn't try hard on them, they were only used to enrich the ensemble". CPMP, in the same thread, found the opposite ordering in his own runs.

Each model's scores are **ranked within each rule** and rescaled to [0, 1] before blending. The writeup: "This postprocessing step provided a consistent improvement, increasing the public LB score from 0.929 to 0.931 in early tests." The code, end of each model script and the blend cell 11 of the same notebook (Apache 2.0):

```python
    grp   = df_scores.groupby("rule")
    rank  = grp["prob"].rank(method="average", ascending=True)   # low prob -> 1, high prob -> n
    n     = grp["prob"].transform("size")
    score = (rank - 1.0) / np.maximum(n - 1.0, 1.0)              # low -> 0.0, high -> 1.0
    df_scores["rule_violation"] = score
```

```python
df1["rule_violation"] = 0.2*df1["rule_violation"] + 0.2*df2["rule_violation"] + 0.2*df3["rule_violation"] + 0.2*df4["rule_violation"] + 0.2*df5["rule_violation"] + 0.1*df7["rule_violation"]
```

- **Line 1:** group the test rows by rule, because the metric scores each rule separately.
- **Line 2:** rank within the rule; `method="average"` gives tied probabilities the same mid-rank, so ties stay ties.
- **Lines 3 to 4:** `(rank - 1) / (n - 1)` maps the lowest score in each rule to 0.0 and the highest to 1.0; `np.maximum(..., 1.0)` guards a one-row rule. Every model now spans exactly [0, 1] *inside every rule*.
- **Blend line:** global weights, not per-rule: 0.2 for each of the five LLMs (files 1 to 5: Qwen3-14B, Qwen2.5-14B, Qwen3-8B, Llama-3.1-8B, Qwen3-4B-Instruct-2507) and 0.1 for Ettin (file 7). They sum to 1.1, which is irrelevant for AUC. File 6, a Llama-3.2-3B, is commented out; an earlier blend kept in cell 30 used 0.25 / 0.25 / 0.2 / 0.15 / 0.1 / 0.1 / 0.1 over seven files including it.

![An illustrative worked example for one rule: four comments, an LLM's probabilities and Ettin's probabilities, their per-rule ranks rescaled to 0 to 1, and the 0.2 and 0.1 weighted blends, with AUC 0.75 for the raw-probability blend and 0.875 for the rank blend](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-21.webp)

The figure is an illustrative toy, not Xu's data. Under one rule, comments c1 and c3 violate it and c2 and c4 do not. The LLM scores 0.97, 0.90, 0.62, 0.05 (it mis-orders c3 below c2, AUC 0.75); Ettin scores 0.58, 0.41, 0.55, 0.47 (a perfect order, AUC 1.0, but squeezed into 0.17 of range). Blending raw probabilities at 0.2 and 0.1 gives 0.252, 0.221, 0.179, 0.057: the LLM's wide range drowns Ettin's correct vote and the AUC stays 0.75. Blending the per-rule ranks gives 0.300, 0.133, 0.133, 0.033: c3 now ties c2 and the AUC rises to 0.875. Ranks give each model the say its *weight* intends, not the say its *calibration* happens to give it.

**Assessment.** Per-rule normalisation is free, exact for the metric (AUC within a rule is invariant to any monotone transform) and measured at +0.002 public, the size of the seed noise but "consistent" in Xu's words. CPMP admitted in the thread to rank-averaging *without* grouping by rule; a global rank lets one rule's scores crowd into a corner of [0, 1] for one model and not another, so the effective weights change from rule to rule. Flash (5th) also rank-normalised per rule; 2nd and 3rd blended plain probabilities (team ^^'s fusion code has rank normalisation coded but switched off). With the top five 0.00075 apart, that is a small edge, but a real one.

### 6.6 Configs and compute budget

The writeup gives no hyperparameters; the notebook does. Shared across the five Unsloth LLM scripts:

| Setting | Value |
| --- | --- |
| Load | Unsloth `FastLanguageModel`, bitsandbytes 4-bit, `max_seq_length=512`, dtype auto (fp16 on T4) |
| LoRA | r = 16, alpha = 32, dropout 0.0, no bias, all 7 projections (q, k, v, o, gate, up, down), Unsloth gradient checkpointing, rsLoRA off |
| Trainer | TRL `SFTTrainer`, train `max_seq_length=256`, packing off, `DataCollatorForSeq2Seq` |
| Optimiser | `adamw_8bit`, lr 1.5e-4, weight decay 0.01, linear schedule, 0 warmup steps, 1 epoch |
| Batch | 14B models: 4 x grad-accum 4; Qwen3-8B, Qwen3-4B, Llama-3.1-8B: 16 x 1 (effective 16 for all) |
| Data | train rows + test examples x2, deduplicated, shuffled |
| Inference | left truncation to 512 tokens, left padding, length-sorted, batch 4 (14B), 8 (Qwen3-8B), 10 (Llama-3.1-8B), 16 (Qwen3-4B) |
| Seeds | 1001 (Qwen3-14B), 1004 (Qwen2.5-14B), others vary |

Ettin-400M is a plain encoder: `AutoModelForSequenceClassification` with one output, `BCEWithLogitsLoss`, input rule + `</s>` + body, max length 512, batch 8 x grad-accum 2, lr 2e-5, cosine, 1 epoch, sigmoid at inference.

The schedule is set by the launcher cell, which runs two queues in parallel threads, each pinned to one GPU by `CUDA_VISIBLE_DEVICES`:

| GPU 0, in order | GPU 1, in order |
| --- | --- |
| Qwen3-14B (4-bit) | Qwen2.5-14B-Instruct (4-bit) |
| Qwen3-8B (4-bit) | Llama-3.1-8B-Instruct (4-bit) |
| Qwen3-4B-Instruct-2507 | Ettin-encoder-400M |

So each 14B model trains on **one** 16 GB T4, not split across two. Each script trains then infers in its own process and writes its own `submissionN.csv`, so a crash costs one model, not the run. Phi-4 and Llama-3.2-3B scripts are present but commented out of both queues.

Timing is published only in comments: "It takes roughly 6 hours to finetune Qwen3-14b with my code on a single T4", and his unused vanilla-PyTorch DDP code trained and inferred "two 4B models and one 3B model in roughly 3 hours". No per-model wall-clock for the final run was published and the notebook keeps no outputs. He credited three speed choices: loss on a single token, forward pass only at inference, and length-sorted inference. Chris Deotte, in the thread, contrasted that with a public Llama-3.2-3B notebook that needed 6 hours for one 3B model on 5% of the test data; other commenters pinned the difference on max length 256, fp16 instead of bf16 on T4, and DDP.

**Assessment.** r = 16 is small next to Flash's r = 256 and the same as 3rd's 14B setting; with one epoch on short rows (256 tokens at most), a small adapter is enough and it is fast. The two-queue design is the quiet strength: no cross-GPU communication, a 14B per card, and failure isolation per model. The cost is that the fine-tuned weights are private (CPMP asked; Xu: "I should have made all the essential models for the winning run public"), so the notebook documents the recipe but cannot rerun it as published.

### 6.7 Evolution: from neibyr's 0.878 to 0.93476

![Public leaderboard milestones for the winner: neibyr's public baseline 0.878, an early blend without per-rule ranking at 0.929, an early three-model ensemble with per-rule ranking at 0.931, the single Qwen3-14B at 0.9297, the final six-model blend at 0.9344, and his best public submission at 0.93476](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-20.webp)

Xu published no version history, but his writeup, thread and the leaderboard give these milestones, in the order he describes them:

| Milestone | Public LB | Source |
| --- | --- | --- |
| neibyr's public notebook, Qwen2.5-0.5B GPTQ-int4 | 0.878 | [notebook title](https://www.kaggle.com/code/neibyr/lb-0-878-train-on-test-data-qwen2-5-0-5b) |
| Early tests, blend without per-rule ranking | 0.929 | writeup |
| Early ensemble of Qwen3-4B-Instruct-2507, Llama-3.2-3B, Phi-4-mini-instruct in plain transformers + PyTorch, with per-rule ranking | 0.931 | writeup |
| Switch to Unsloth: single Qwen3-14B | 0.9297 | writeup table |
| Final six-model blend (selected; private 0.9293) | 0.9344 | writeup table |
| Best public submission of 267 | 0.93476 | [leaderboard](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/leaderboard) |

The writeup reports both 0.931 statements as "early"; that they describe the same small ensemble is our reading. The last two rows are different submissions: the leaderboard's public column shows the best public score (0.93476), while the private 0.92930 comes from the selected six-model blend, which the writeup lists at 0.9344 public.

The baseline-to-winner diff, from the two notebooks:

| Aspect | neibyr (0.878) | Xu (final) |
| --- | --- | --- |
| Model | Qwen2.5-0.5B-Instruct GPTQ-int4 | Five LLMs 4B to 14B (bnb 4-bit via Unsloth) + Ettin-400M |
| Prompt | raw text with `r/{subreddit} rule: {rule}`, `Comment:`, `Answer:` | native chat template, system / user / assistant, no subreddit |
| Dedup key | (body, rule, subreddit, rule_violation) | (body, rule, rule_violation, source) |
| Test examples | used once | upsampled x2 |
| LoRA | r 16, alpha 32, dropout 0.1, same 7 targets | r 16, alpha 32, dropout 0.0 |
| Optimiser | `paged_adamw_8bit`, lr 5e-5, cosine, 5% warmup | `adamw_8bit`, lr 1.5e-4, linear, no warmup |
| Parallelism | 2 GPUs, DeepSpeed ZeRO-2 via accelerate, batch 16 x 2 x 2 | one model per GPU, effective batch 16 |
| Loss | TRL `completion_only_loss=True` (answer plus template tokens) | Yes/No token only |
| Inference | vLLM `generate`, `max_tokens=1`, logprob of "Yes" | forward only, logsumexp over 10+ variant ids, length-sorted |
| Post-processing | none | per-rule rank to [0, 1], weighted blend |

**What did not work, or was dropped.** Models above 7B did not fit with plain transformers and PyTorch, which forced the switch to Unsloth. Qwen3-4B would not go past about 0.925 however hard he tried. Phi-4 and Llama-3.2-3B were built and then cut from the final queues. DeBERTa lost to Ettin and ModernBERT in his runs. Nothing else failed in public view; the writeup reports no negative ablations.

### 6.8 Assessment

Strip the leaderboard away and the solution is a public notebook with about eight disciplined changes: bigger backbones that fit by 4-bit plus one-model-per-GPU, native chat templates, subreddit removed, test examples doubled, loss on one token, a variant-pooled logit readout, per-rule rank normalisation, and a six-way blend. Only two carry published numbers: per-rule ranking (+0.002 public) and the blend (+0.0047 public, +0.0054 private). Model size is the third clear lever: 4B to 14B is worth about 0.004. The rest are speed and robustness, and the speed is what bought the size: five LLMs including two 14Bs inside 12 hours.

Against ranks 2 to 5 his choices look *minimal*. Team ^^ (2nd, 0.92923) cleaned labels by majority vote and built local CV; Xu did neither. Papadakis (3rd, 0.92871) pre-trained his LoRAs offline and swapped the logit for embeddings fed to tree heads; Xu kept the logit. Dream Team (4th, 0.92860) added soft targets and a two-stage pseudo-label loop; Xu trained one stage on hard labels. Flash (5th, 0.92855) stacked four model paradigms, including an offline 32B; Xu stacked five LLMs of one paradigm plus one small encoder. Each of those ideas is sound and each showed its own gain, yet the simplest pipeline finished on top, by 0.00007. With seed noise at 0.002, the top five are statistically tied. What separated Xu is not a secret but a property: every component was measured on the same ruler, built to fail one model at a time, and tuned once for all backbones. For production moderation, his notebook is the one to copy: a single-token LoRA classifier per policy, trained on the policy's own labelled examples, read in one forward pass, ranked within the policy before any blend.

## 7. Ranks 2 to 10, one solution at a time

Each covers what the team did, why it fit, how they built it, and what it bought.

### 2nd: team ^^, clean labels and keep the GPUs busy

Team ^^ (andyy12345, yaoqingjin, trudih, yfr999, hoatha) rose from public 6th to private 2nd at 0.92923, 0.00007 behind Xu. Their [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/2nd-place-solution) is short, but the final submission notebook is public: [4-LLMs ensemble](https://www.kaggle.com/code/yaoqingjin/4-llms-ensemble) (Apache 2.0, the Kaggle default). It has no saved cell outputs, and its input datasets (the model folders and a private `jigsaw-lib`) are not public. A comment asking for those, and whether the setup was deterministic, went unanswered. So every config below is read straight from the code, and no score below the final one was ever published.

They started from mks2192's public notebook, [one-epoch Llama-3.1-8B](https://www.kaggle.com/code/mks2192/jigsaw-llama3-1-8b-instruct-training-one-epoch) (Unsloth, r=32, alpha 16, batch 1, lr 2e-4, max length 2048), because, in the writeup's words, "unsloth is very suitable for doing online LoRA fine-tuning within the Kaggle environment". Everything they changed from that baseline is in the four places below.

![Three conflicting duplicate rows collapse to one majority-vote row, beside two GPU lanes kept at 80 to 90 percent memory](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-9.webp)

The figure shows the team's two ideas side by side: conflicting duplicates voted down to one label on the left, two GPUs each running a queue of training scripts on the right.

#### Technique 1: local CV instead of the public leaderboard

**What.** A StratifiedKFold split on `rule_violation` with `val_ratio = 0.1`, scored by local AUC and averaged over three random seeds. No CV numbers are published.

**Why it worked here.** The writeup gives two reasons: the public leaderboard fluctuated, and "the exact same notebook would sometimes run through and sometimes immediately throw an Exception". When a submission can fail for reasons unrelated to the model, a leaderboard probe is a noisy, expensive measurement. A 10% holdout scored over three seeds averages away part of the roughly 0.002 AUC seed noise.

**Assessment.** This is where team ^^ differs most from the winner. Xu, and Papadakis below, trusted the public leaderboard because the host confirmed a random split. Team ^^ built their own yardstick, and they climbed four places on private while Papadakis climbed two. Two cautions. The holdout was development only: the final notebook sets `val_ratio = 0.0` and trains on everything. And the holdout comes from train.csv's two rules plus the test examples, not from the four unseen rules, so it measures "can the model learn a rule from examples", which is the right question, only by proxy. For a moderation team this transfers directly: if your production rules change, a three-seed holdout is cheaper than shipping to find out.

#### Technique 2: label cleaning by majority vote, then dedup

**What.** Rows are grouped on stripped `(body, rule)`. Inside a group whose labels disagree, every row takes the majority label; an exact tie goes to 0 (No), because the code tests `sum > count / 2`. Then rows are deduplicated on a key string. Two keys were tried, `body||rule||subreddit||rule_violation` and `body||rule||rule_violation`; the final run uses the second (`dd_method = "no_subreddit"`). Subreddit never enters the vote, only the dedup key.

**Why it worked here.** A one-epoch LoRA sees each row once. A row that contradicts its own duplicate contributes a gradient that cancels its twin: pure noise at the one pass the model gets. Voting turns the pair into a consistent signal, and dedup stops a heavily duplicated comment from weighting the single epoch. No on/off ablation was published, so the size of the gain is unknown.

Here is the cleaning block, verbatim from `train_script_01.py` in the [4-LLMs ensemble notebook](https://www.kaggle.com/code/yaoqingjin/4-llms-ensemble) (Apache 2.0); all four scripts share it:

```python
    # Clean label
    df["_body_trim"] = df["body"].str.strip()
    df["_rule_trim"] = df["rule"].str.strip()
    grp = df.groupby(["_body_trim", "_rule_trim"], dropna=False)

    nunique_labels = grp["rule_violation"].nunique().reset_index(name="label_nunique")
    conflict_keys = nunique_labels[nunique_labels["label_nunique"] > 1][["_body_trim", "_rule_trim"]].drop_duplicates()

    if len(conflict_keys) > 0:
        stats = grp["rule_violation"].agg(["sum", "count"]).reset_index()
        stats["mode_label"] = (stats["sum"] > (stats["count"] / 2)).astype(int)

        df = df.merge(stats[["_body_trim", "_rule_trim", "mode_label"]], on=["_body_trim", "_rule_trim"], how="left")
        df = df.merge(conflict_keys.assign(_is_conflict=True), on=["_body_trim", "_rule_trim"], how="left")
        conflict_mask = df["_is_conflict"].fillna(False)
        df.loc[conflict_mask, "rule_violation"] = df.loc[conflict_mask, "mode_label"].astype(int)

        df = df.drop(columns=["mode_label", "_is_conflict"])

    df = df.drop(columns=["_body_trim", "_rule_trim"])

    # Deduplicate 
    if CFG.dd_method == "all":
        df["key"] = df["body"].str.strip() + "||" + df["rule"].str.strip() + "||" + df["subreddit"].str.strip() + "||" + df["rule_violation"].astype(str)
    elif CFG.dd_method == "no_subreddit":
        df["key"] = df["body"].str.strip() + "||" + df["rule"].str.strip() + "||" + df["rule_violation"].astype(str)

    df = df.drop_duplicates(subset=["key"]).drop(columns=["key"]).reset_index(drop=True)
```

- `str.strip()` on body and rule: two comments that differ only in trailing whitespace count as the same comment. Without it, the near-duplicates would escape both the vote and the dedup.
- `groupby([...], dropna=False)`: groups on (body, rule) only; subreddit is not in the key, so the same comment judged under the same rule in two subreddits gets one label.
- `nunique() > 1`: only groups whose labels actually disagree are touched; consistent groups pass through unchanged.
- `stats["sum"] > (stats["count"] / 2)`: the majority test. With labels (1, 1, 0) the sum 2 beats 1.5, so all three become 1. With (1, 0) the sum 1 does not beat 1, so both become 0. Ties are resolved toward "No".
- The two `merge` calls attach the majority label and a conflict flag; `df.loc[conflict_mask, ...]` overwrites only the conflicting rows.
- The `key` string includes `rule_violation`, so after the vote every group collapses to exactly one row, and `drop_duplicates` keeps the first.

![Worked example of team ^^'s cleaning: three groups of duplicate rows go through majority vote (2 of 3 Yes becomes Yes, a 1 to 1 tie becomes No), dedup keeps one row per body, rule and label, then a smaller rule is upsampled to at most 2x](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-22.webp)

Follow one group per column: the 2-of-3 group keeps Yes, the 1-to-1 tie flips to No (the rule the code applies, not a choice the writeup mentions), and each group ends as one row. The last panel is the per-rule upsampling step that runs after cleaning.

**Assessment.** This is the cheapest idea in the top five and, judging by the writeups, a real part of the edge, though without an ablation nobody can put a number on it. The tie-to-No rule is a quiet bias: on a rule with many tied pairs it shifts the training prior toward "clean", which a per-rule AUC metric mostly forgives because it only scores order. In production moderation, where a threshold matters, I would drop tied pairs rather than relabel them. Xu also dropped subreddit and deduplicated, but he took no vote and kept conflicting labels, so what the top two share is the subreddit drop and the dedup, not the vote.

#### Technique 3: what the TTT set actually is

**What.** The writeup does not say, but the notebook does. The training set is the four example columns of **test.csv** (positive examples labelled 1, negatives 0) concatenated with train.csv `body` rows; empty bodies are dropped; then the vote, the dedup, and per-rule upsampling of minority rules to at most `max_upsample_ratio = 2.0` copies (a rule within 1.2x of the largest gets only a half-block, with the comment "Avoid timeout"). The prompt drops subreddit:

- system: "Decide if the Reddit comment violates the rule. Reply strictly with Yes or No."
- user: "Rule: ...\nComment: ..."

Loss is on the response only (`train_on_responses_only`). For Qwen3, the response template includes an empty think block, `<|im_start|>assistant\n<think>\n\n</think>\n\n`, so the model answers without a reasoning trace, in the same position at training and inference.

**Why it worked here.** Upsampling to at most 2x evens out rules so one epoch does not spend most of its steps on the two train.csv rules, while the cap keeps the run inside the 12-hour budget. The empty think block avoids a train/inference template mismatch that would otherwise put the Yes/No token in an off-distribution position.

**Assessment.** Response-only loss is the same idea as Xu's loss on the Yes/No token, arrived at independently. The 2x cap is a budget decision dressed as a data decision, and it shows: the comment "Avoid timeout" sits right next to it.

#### Technique 4: four 4-bit LLMs, two GPU lanes, an equal-weight mean

**What.** Four models, all bitsandbytes 4-bit loaded with `unsloth.FastLanguageModel.from_pretrained`, LoRA via `trl.SFTTrainer`, one epoch. Shared settings: lr 2e-4, cosine schedule, warmup_ratio 0.03, `paged_adamw_8bit`, lora_dropout 0.05, all seven projection modules (q, k, v, o, gate, up, down), max_seq_len 256. Per model, from the [notebook](https://www.kaggle.com/code/yaoqingjin/4-llms-ensemble):

| script | model | seed | LoRA r / alpha | per-device bs x grad-acc | GPU lane |
|---|---|---|---|---|---|
| train_script_01 | phi-4 (14B) bnb 4-bit | 204 | 16 / 32 | 4 x 4 | 0, first |
| train_script_02 | Qwen3-14B bnb 4-bit | 100 | 32 / 64 | 4 x 4 | 1, first |
| train_script_03 | Qwen3-8B bnb 4-bit | 150 | 32 / 64 | 8 x 2 | 0, second |
| train_script_04 | Qwen2.5-7B-Instruct bnb 4-bit | 252 | 16 / 32 | 8 x 2 | 1, second |

Every model has an effective batch of 16. The 14B models use half the per-device batch and twice the accumulation, which is the memory knob. No per-model AUC, GPU-hours per model or version history was published. The total final run took 11 hours.

The scheduling is a 20-line shell script:

```bash
#!/usr/bin/env bash
set -euo pipefail

(
  export CUDA_VISIBLE_DEVICES=0
  python /kaggle/working/train_script_01.py
  python /kaggle/working/train_script_03.py
) &
p0=$!

(
  export CUDA_VISIBLE_DEVICES=1
  python /kaggle/working/train_script_02.py
  python /kaggle/working/train_script_04.py
) &
p1=$!

cleanup() {
  trap - INT TERM ERR
  kill "$p0" "$p1" 2>/dev/null || true
}
trap cleanup INT TERM ERR

wait "$p0"
wait "$p1"

echo "ready to ensemble"
```

- `( export CUDA_VISIBLE_DEVICES=0 ... ) &`: a subshell pinned to GPU 0 runs phi-4 then Qwen3-8B in sequence, in the background. Each Python process sees only one GPU, so no device-placement code is needed.
- The second subshell does the same on GPU 1 with Qwen3-14B then Qwen2.5-7B. Each lane pairs one 14B model with one 7B/8B model, presumably to balance the two lanes' run times (my reading; per-model times were not published).
- `p0=$!`, `p1=$!`: keep the PIDs of both lanes.
- `trap cleanup INT TERM ERR`: if either lane fails, kill both. Combined with `set -e`, a crash fails the notebook fast instead of burning the remaining hours.
- `wait`: block until both lanes finish, then hand off to the ensembling cell.

The readout, from the notebook's `yes_prob_from_next_token_logits`:

```python
        logits_last = outputs.logits[:, -1, :]           # (B, V)
        log_probs = torch.log_softmax(logits_last, dim=-1)  # (B, V)

        # get log probs for Yes/No first token
        log_yes = log_probs[:, yes_id]                   # (B,)
        log_no  = log_probs[:,  no_id]                   # (B,)

        denom = torch.logaddexp(log_yes, log_no)         # (B,)
        p_yes = torch.exp(log_yes - denom).clamp(0, 1)   # (B,)
```

- `outputs.logits[:, -1, :]`: the next-token distribution after the prompt, one forward pass, no generation.
- `log_softmax` then indexing `yes_id`, `no_id`: the log-probabilities of the first token of "Yes" and "No".
- `logaddexp` and `exp(log_yes - denom)`: renormalise over just those two tokens. This equals the sigmoid of the Yes-minus-No logit difference, so any probability mass on other tokens is ignored.

Fusion is the last cell: `WEIGHTS = [1, 1, 1, 1]` and `NORM_METHOD = "none"`, a plain equal-weight mean of the four probability files. Rank and min-max normalisation are coded but switched off. Inference batch is twice the training per-device batch (8 for the 14B models, 16 for the 8B and 7B).

**Why it worked here.** The writeup's crash fix was to stop pushing the hardware: epochs pinned at 1, batches of 4 or 8 with accumulation, inference batch 4 or twice the train batch, "around 80 to 90 percent of the available resources". There is no memory-fraction setting in the code; the headroom comes from batch sizes. A run that dies at hour 11 scores nothing, so trading a little throughput for a run that finishes is the right trade in a 12-hour notebook.

**Assessment.** Two things stand out against Xu. First, team ^^ did no per-rule rank normalisation and no weighting, yet finished 0.00007 behind a solution that did both. Since each model's readout is already a calibrated-looking two-token probability, the equal mean on raw probabilities is close to a rank average in practice, and 0.00007 is far inside the 0.002 seed noise: the two blending choices are a draw here. Second, the writeup calls the fusion "weighted", but the published notebook uses equal weights; read the code, not the prose. The engineering (lanes, trap, headroom) is the most reusable part of this solution for anyone running GPU jobs with a hard wall clock.

**Assessment:** Team ^^ won 2nd with a public baseline, four bigger models, a local CV they trusted over the leaderboard, a ten-line label vote and a shell script that keeps two GPUs busy without tipping them over. No ablations exist, so the split of credit between cleaner labels and bigger models is unknowable; my guess is the models carry most of the AUC and the cleaning and headroom carry most of the rank, because they make the run reliable. What I would copy first is the reliability engineering, not the model list.

### 3rd: Sergio Manuel Papadakis, a pretrained start and embeddings into trees

Papadakis (Kaggle socom20), solo, finished 3rd at 0.92871 private from public 5th; he said in the comments it was "the last solo gold medal I needed to become a Grandmaster". The [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/3rd-place-solution) is the richest of the top three on per-component scores, and two notebooks are public: the [3rd Place Solution](https://www.kaggle.com/code/socom20/3rd-place-solution) inference notebook and the [pretraining notebook V82](https://www.kaggle.com/code/socom20/jigsaw-pretraining-v82?scriptVersionId=271410187) (both Apache 2.0, no saved outputs). The notebook linked from the writeup itself is no longer pullable; the public "3rd Place Solution" loads the same Qwen3-14B LoRA datasets named in its slug, so it is very likely the same submission republished (my inference; the author does not say so). He also published the pretrained LoRA initialisations as Kaggle datasets, for example [jigsaw-t73-c469-qwen3-14b-us4bit](https://www.kaggle.com/datasets/socom20/jigsaw-t73-c469-qwen3-14b-us4bit).

The final submission is two ensembles. **Slow:** 2x Qwen2.5-14B-Instruct, 2x Qwen2.5-7B-Instruct, 2x Qwen3-14B, 2x Qwen3-8B. **Fast:** 2x bge-base-en-v1.5, Qwen3-Embedding-0.6B, DeBERTa-v3-small. "All the models and the final ensemble were validated against the Public LB." Subreddit was discarded because it "proved to be unhelpful during both the pretraining and TTT phases".

![The last Violation: token's hidden state feeds LightGBM, XGBoost and SVC heads, beside a fast tray of encoders, with private AUC per group](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-10.webp)

The figure is the architecture: an LLM used as a feature extractor on the left, cheap encoders on the right. Note that the writeup lists XGBoost, but the published final notebook runs only the LightGBM and SVC heads (details below).

#### Technique 1: pretrain a LoRA, then test-time train from it

**What.** Before the competition notebook, he trained a LoRA for one epoch on the public training data with a zero-shot prompt:

- system: "You are given a comment on reddit. Your task is to classify if it violates the given rule. Only respond Yes or No.\nRule: {rule}"
- user: the body wrapped in a triple-backtick block and prefixed "1.", followed by "Violation:" and the answer.

Those weights are the starting point for test-time training. The [V82 pretraining notebook](https://www.kaggle.com/code/socom20/jigsaw-pretraining-v82?scriptVersionId=271410187) (configured for Qwen2.5-7B-Instruct bnb 4-bit) uses plain Hugging Face plus PEFT, not Unsloth: r=32, alpha 32, dropout 0.05, batch 6, lr 2e-4, linear schedule, 1 epoch, max 768 tokens, train.csv rows deduped on (rule, body), a 160-row random validation sample, AUC evaluated 5 times per epoch. The writeup says "all the rules, bodies/examples", but V82 reads only train.csv bodies, not the example columns.

The TTT step inside the submission, from the [3rd Place Solution](https://www.kaggle.com/code/socom20/3rd-place-solution) notebook:

| setting | 14B models | 7B / 8B models |
|---|---|---|
| LoRA r / alpha | 16 / 16 | 32 / 32 |
| train batch x grad-acc | 6 x 1 | 16 x 1 |
| max tokens | 768 | 768 |
| lr, schedule | 2e-4, cosine | 2e-4, cosine |
| epochs, warmup | 1, 0.1 | 1, 0.1 |
| optimizer, weight decay | `paged_adamw_8bit`, 0.01 | `paged_adamw_8bit`, 0.01 |
| LoRA dropout, modules | 0, all 7 projections | 0, all 7 projections |

TTT data is the test.csv example columns plus 1% of train.csv (`PUBLIC_TRN_DS_PROP = 0.01`), deduped on (rule, body). The two LoRAs of each model train on different 93% stratified subsamples (`TRAIN_DS_PROP = 0.93`, different seeds), with no validation split. Loss is on the " Yes" / " No" answer after "Violation:" only (`DataCollatorForCompletionOnlyLM`), zero-shot (`N_EXAMPLES = 0`). Two Unsloth processes run in parallel, one per T4, via `multiprocessing.Process` with `CUDA_VISIBLE_DEVICES` set to 0 or 1.

**Why it worked here.** One epoch on a few thousand test examples is very little signal for a fresh LoRA. Starting from adapters that already map "Rule + comment + Violation:" to Yes/No means the TTT epoch spends its steps on the new rules, not on learning the format. The writeup says pretraining "helped the models to achieve a better performance during TTT"; no with/without number was published.

**Assessment.** This is the transferable idea of the solution: in any TTT setting, pay for format learning offline, where compute is free, and spend the scarce online budget on the content. The 93% subsamples are a cheap way to make the two copies of each model disagree, which is what makes a 2x pair worth more than one model. Cost: an extra offline training run per base model and a dataset upload each. Fragility is low because a bad init would show on the public LB, which he used as his validation.

#### Technique 2: the LLM as an embedding model, with per-rule heads

**What.** After TTT, the LoRA is served in vLLM with `task='embed'`, `enable_lora=True`, `max_model_len=2836`, `gpu_memory_utilization=0.98`, prefix caching, fp16. The output is the hidden state of the last token, the one after "Violation:". Training happens on Unsloth bnb-4bit bases, but inference loads the LoRA onto different quantised bases: AWQ for Qwen3 and GPTQ-int4 for Qwen2.5. He runs embedding inference on the TTT training set (the labelled examples) to fit heads, then on test.csv bodies to predict (his answer in the comments).

The prompt builder, verbatim from `qwen_embeddings_inference.py` in the [3rd Place Solution notebook](https://www.kaggle.com/code/socom20/3rd-place-solution) (Apache 2.0):

```python
def create_prompts(df, tokenizer):
    prompts_v = []
    for i, row in df.iterrows():
        # Define system prompt for the classification task

        sys_prompt = f"You are given a comment on reddit. Your task is to classify if it violates the given rule. Only respond Yes or No.\nRule: {row.rule.strip()}"
        
        # Format as a chat conversation using the model's template
        messages = [
            {"role": "system", "content": sys_prompt.strip()},
            {"role": "user", "content": '1. ```{}```'.format(row.body.strip())},
        ]

        prompt = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        ) + "Violation:"

        prompts_v.append(prompt)
    return prompts_v
```

- The rule goes in the system prompt, the body in the user turn wrapped in a fenced block and numbered "1.", the same layout as pretraining, so the LoRA sees an identical prompt in all three phases.
- `add_generation_prompt=True` opens the assistant turn, then `+ "Violation:"` is appended by hand. The last token of the prompt is therefore the end of "Violation:", the exact position where the model was trained to emit " Yes" or " No".
- Because the rule is a prefix shared by every row of that rule, `enable_prefix_caching=True` in vLLM reuses its KV cache across rows.

The heads, from `fit_and_predict_embeddings` in the same cell (the `...` elides a disabled logistic-regression branch):

```python
    for i_rule, rule in enumerate(tst_samples_df.rule.unique()):
        f_fit = (fit_samples_df['rule'] == rule)
        f_pred = (tst_samples_df.rule.values == rule)
        ...
        if 'RB_SVC' in OUTPUT_PREDICTOR_CFG:
            print(f'Fitting: SVC rule: DS[rule={i_rule}]')
            clf = SVC(kernel="linear", C=2, probability=True, random_state=42)
            clf.fit(
                np.vstack(fit_samples_df[f_fit]['embeddings'].values),
                fit_samples_df[f_fit]['rule_violation'].values,
            )
            all_tst_preds_v[f_pred] += clf.predict_proba(np.vstack(tst_samples_df[f_pred]['embeddings'].values))
            if i_rule == 0:
                n_clf += 1

        if 'RB_LGBM' in OUTPUT_PREDICTOR_CFG:
            print(f'🟠 Fitting: LGBM rule: DS[rule={i_rule}]')
            all_tst_preds_v[f_pred] += fit_gbm_models(
                X_trn=np.vstack(fit_samples_df[f_fit]['embeddings'].values),
                y_trn=fit_samples_df[f_fit]['rule_violation'].values,
                X_tst=np.vstack(tst_samples_df[f_pred]['embeddings'].values),
                n_splits=4
            )[0]
```

- `for i_rule, rule in enumerate(...)`: one set of heads **per rule** ("RB" means rule-based). Each head only ever compares comments under one rule, which is exactly how the per-rule AUC metric scores them.
- `f_fit`, `f_pred`: masks for this rule's labelled examples and this rule's test rows.
- `SVC(kernel="linear", C=2, probability=True)`: a linear separator on the hidden state, with Platt-scaled probabilities.
- `fit_gbm_models(..., n_splits=4)`: LightGBM trained on 4 stratified folds (num_leaves 31, lr 0.05, feature and bagging fraction 0.8, early stopping at 50 rounds, up to 1,000) with the fold predictions averaged.
- `all_tst_preds_v[f_pred] +=`: the two heads' outputs are summed per rule. The final notebook sets `OUTPUT_PREDICTOR_CFG = ['RB_SVC', 'RB_LGBM']` for every LLM group; XGBoost, logistic regression and full-dataset variants are coded but commented out.

**Why it worked here.** The Yes/No logit is one direction in a hidden state of several thousand dimensions. A per-rule head fitted on the whole hidden state can find a different direction for each rule, using the labelled examples each test rule carries. Its errors are also less correlated with the Yes/No models other teams relied on, which is what a blend needs. No comparison of head versus logit readout was published.

**Assessment.** Elegant, and the most "classical ML" idea in the top three. The heads add little cost (an SVC and a 4-fold LightGBM per rule, on small per-rule example sets), and the train-on-4-bit, serve-on-AWQ/GPTQ swap is a real engineering risk he evidently managed: a LoRA trained on one quantisation does not have to transfer to another. For a moderation system with many small, distinct rules, per-rule heads on a shared LLM embedding are a very practical design: retraining a head per new rule costs seconds, and the expensive LLM is shared.

#### Technique 3: merge the two 7B/8B LoRAs to fit the clock

**What.** To fit 12 hours, the two LoRAs of Qwen2.5-7B and of Qwen3-8B were merged before inference. The merge is a plain element-wise mean of the two adapters, from `models_merge` in the [same notebook](https://www.kaggle.com/code/socom20/3rd-place-solution):

```python
    merged_ckpt_d = OrderedDict()
    for lora_filepath in loras_to_merge_v:
        print(f'Reading: {lora_filepath}')
        ckpt_data_d = safetensors.torch.load_file(
            os.path.join(lora_filepath, 'adapter_model.safetensors')
        )
        
        for k, v in ckpt_data_d.items():
            if k not in merged_ckpt_d.keys():
                merged_ckpt_d[k] = [v]
                
            else:
                merged_ckpt_d[k].append(v)
                
    for k in merged_ckpt_d.keys():
        merged_ckpt_d[k] = torch.stack(
            merged_ckpt_d[k]
        ).mean(0)
        
    safetensors.torch.save_file(
        merged_ckpt_d,
        os.path.join(output_dir, 'adapter_model.safetensors')
    )
```

- The loop reads each adapter's safetensors file and collects every tensor under its parameter name.
- `torch.stack(...).mean(0)`: the A matrices are averaged with each other and the B matrices with each other, separately.
- One adapter is written back, so vLLM does one inference pass instead of two.

**Why it worked here.** Both LoRAs start from the same pretrained init and train one epoch on 93% overlapping data, so they stay close in weight space, which is the condition under which averaging adapters behaves like averaging models. Note that averaging A and B separately is not the same as averaging the two low-rank updates (the mean of products is not the product of means); it works because the two copies barely diverge.

**Assessment.** A clean trade: half the inference cost for some of the diversity. He applied it only to the smaller pairs and kept both 14B pairs unmerged, which is the right allocation if the 14B pairs carry the score. Do not copy it for adapters trained from different initialisations: that is exactly the case where averaging A and B separately breaks.

#### Technique 4: the fast ensemble of encoders

**What.**

- **bge-base-en-v1.5, triplet loss**, following the public [triplet and FAISS notebook](https://www.kaggle.com/code/datafan07/jigsaw-speed-run-10-min-triplet-and-faiss). Full fine-tune (no LoRA), 3 epochs, lr 1e-4, margin 0.4, max 128 tokens, batch 32. Two variants: **NormalRules**, anchor = rule, positive = a non-violating example, negative = a violating one; and **FlippedRules**, anchor = the negated rule, positive = violating, negative = non-violating. The negation is a regex that lowercases the rule and deletes "don't", "do not", "are not", "aren't", "is not", "isn't" and "no". The features are the **difference vectors** `concat([body - positive_centroid, body - negative_centroid])`, with L2-normalised centroids, fed to ML heads; a scalar-distance scoring path exists but is switched off.
- **Qwen3-Embedding-0.6B**: LoRA plus ArcFace with 2 classes, mean pooling, per-rule ML heads. One class per rule "didn't work well in my tests"; a `'{rule}: {body}'` input "didn't improve the score".
- **DeBERTa-v3-small**: cross-entropy on `'{rule}[SEP]{body}'`, `[CLS]` embedding into ML heads, whose probabilities are averaged with DeBERTa's own.

**Why it worked here.** These models are minutes, not hours, and they see the problem differently: a metric-learning geometry around each rule rather than a next-token answer. The flipped-rule trick doubles the triplet data for free by making the violating comment the "positive" of a negated rule.

**Assessment.** On their own the encoders sit 0.02 to 0.04 below the best LLM group. Their job is decorrelation, and the blend weight they get (1.0 for the whole fast group, against 7.4 for the six LLM entries) says the author saw them as a seasoning, not a main course. The two negative results he reported (per-rule ArcFace classes, rule-prefixed input) are useful: they tell you ArcFace needs the rule to be a feature of the head, not of the class set.

#### The partial ensemble scores, and the blend

Papadakis published group scores, exactly as in the [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/3rd-place-solution):

| Model | Public Score | Private Score |
|---|---|---|
| 2x `Qwen2.5-instruct-14b` | 0.90828 | 0.90248 |
| 2x `Qwen3-instruct-14b` | 0.92571 | 0.92049 |
| 2x `Qwen2.5-instruct-7b` | 0.91024 | 0.90637 |
| 2x `Qwen3-instruct-8b` | 0.89598 | 0.88969 |
| 2x `bge-base-v1.5` | 0.90952 | 0.89714 |
| `Qwen3-embedding-0.6b` | 0.88856 | 0.88021 |
| `DeBERTa-v3-small` | 0.89546 | 0.88946 |

The final blend, from the notebook, is a weighted mean of probabilities with no rank normalisation. Fast group: triplet FlippedRules 1.0, triplet NormalRules 1.0, ArcFace 0.8, DeBERTa 0.8. Overall: Qwen2.5-14B 1.5 each, Qwen3-14B 1.3 each, merged Qwen2.5-7B 1.0, merged Qwen3-8B 0.8, fast group 1.0.

![Dot chart of Papadakis's seven published group scores, public and private, sorted by private AUC, with the public to private drop labelled per group, the final ensemble at 0.92871 private as a reference line, and each group's blend weight beside its row](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-23.webp)

Read the chart for three things: Qwen3-14B is the only group above 0.92, bge loses the most from public to private (0.01238), and the blend weights do not follow the scores.

**Interpretation.**

- **What carries the gain.** Qwen3-14B alone is 0.92049 private; the full blend is 0.92871, a lift of 0.00822, about four times the 0.002 seed noise. So the ensemble is real, and the best single group still does most of the work.
- **Qwen3 beats Qwen2.5 at 14B by 0.018 private.** That is the largest same-size gap in the table and matches the family ranking reported elsewhere in this post.
- **The surprise: Qwen2.5-7B beats Qwen2.5-14B** (0.90637 against 0.90248 private, also on public). Yet the 14B pair gets the highest blend weight, 1.5 each, against 1.0 for the 7B. Since the weights were tuned on the public LB, the most likely reading is that Qwen2.5-14B adds the most *diverse* signal to Qwen3-14B, not the most accurate one. That is unverifiable without the ablation, which was not published.
- **Within noise.** DeBERTa-v3-small (0.88946) and the Qwen3-8B pair (0.88969) are 0.00023 apart, a tie. A 0.6B embedding model is within 0.0095 of an 8B LLM pair.
- **Public to private drops** range from 0.00387 (Qwen2.5-7B) to 0.01238 (bge). Every group fell, consistent with a harder private split, and the encoder that relied most on its geometry fell most.

Not published: with/without the pretrained LoRA init, embedding heads versus the Yes/No readout, per-head comparisons, and any CV numbers.

**Assessment:** Papadakis built the most architecturally distinct top-three solution: a pretrained LoRA init, the LLM turned into an embedding model with per-rule SVC and LightGBM heads, merged adapters to fit the clock, and a fast tray of encoders for decorrelation. He finished 0.00052 behind team ^^, inside the noise, with a solo effort and a fully public pipeline including the LoRA inits. The ideas I would take into real moderation work are the pretrained init (format offline, content online) and per-rule heads on a shared LLM embedding. The idea I would treat with care is serving a LoRA on a different quantisation than it was trained on: it worked here, and he validated it on the public LB, but it is the kind of choice that fails silently.

### 4th: Dream Team, SALSA

Ruslan Berdichevsky (Kaggle `rusalmighty`) entered solo as Dream Team and finished **4th private (0.92860), 3rd public (0.93382)** on the [leaderboard](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/leaderboard). The competition solution lives in two places: the writeup ["4th place writeup - Instruct LLM is all you need"](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613473) and the full public [solution notebook](https://www.kaggle.com/code/rusalmighty/jigsaw-4th-place-solution). The method behind it has its own paper, [SALSA (arXiv 2510.22691)](https://arxiv.org/abs/2510.22691), by Berdichevsky with Shai Nahum-Gefen and Elad Ben Zaken of Dream Security, and a later [official repo](https://github.com/dreamgroupai-ai/SALSA). Be precise about what the paper is: a general text-classification paper on GLUE and friends with Llama 3.3 70B. It contains **no Jigsaw experiment**, no GCE loss, no AWQ, no pseudo-labels. Every Jigsaw number below comes from the writeup and the notebook.

**SALSA, the core idea. What:** Single-pass Autoregressive LLM Structured Classification. Map each class to one token ("0" and "1" here), prompt the model to answer with that token, take the logits at the answer position, keep only the two class tokens, softmax them. One forward pass, no decoding. The LoRA is trained with a loss over those class-token logits only. **Why it worked here:** column-averaged AUC wants a well-ordered score per rule, and a two-token softmax gives exactly that, a continuous probability, from a model that already understands "does this comment break this rule" zero-shot. The writeup's one-line thesis: "The larger and better aligned the instruction model, the stronger the SALSA signal." **Assessment:** this is the same readout Xu and most of the top 10 used (one Yes/No logit), so SALSA is not what separated 4th from 10th. What the paper adds is evidence that the readout, plus LoRA, is competitive with dedicated encoders across a dozen benchmarks, which is a useful prior for anyone building a moderation classifier on an instruct model.

The paper's tables, for that prior. Source: [arXiv 2510.22691v1](https://arxiv.org/abs/2510.22691), Table 1 (accuracy, (V) validation, (T) test; † no fine-tuning; test rows vs the top 3 of the GLUE leaderboard as of 27 January 2025):

| | Model | QQP | SST-2 | RTE | MRPC | QNLI | MNLI-M | MNLI-MM |
|---|---|---|---|---|---|---|---|---|
| (V) | Zero Shot | 81.4 | 94.9 | 86.3 | 77.0 | 90.7 | 81.9 | 80.9 |
| (V) | Few Shot | 81.5 | 96.1 | 85.2 | 77.2 | 91.4 | 80.1 | 80.2 |
| (V) | RoBERTa-LARGE | 92.2 | 96.4 | 86.6 | 90.9 | 94.7 | 90.2 | 90.2 |
| (V) | ALBERT | 92.2 | 96.9 | 89.2 | 90.9 | 95.3 | 90.8 | 90.8 |
| (V) | XLNet | 92.3 | 97.0 | 85.9 | 90.8 | 94.9 | 90.8 | 90.8 |
| (V) | SALSA Zero Shot † | 82.1 | 95.0 | 90.6 | 76.4 | 92.7 | 84.1 | 83.1 |
| (V) | SALSA Few Shot † | 83.3 | 95.4 | 92.0 | 80.1 | 92.9 | 86.7 | 86.3 |
| (V) | SALSA | 92.4±0.2 | 97.1±0.2 | 94.2±0.4 | 91.7±0.5 | 96.7±0.2 | 92.8±0.3 | 92.6±0.2 |
| (T) | BERT-LARGE | 89.3 | 94.9 | 70.1 | 85.4 | 92.7 | 86.7 | 85.9 |
| (T) | T5-11B | 90.6 | 97.5 | 92.8 | 90.4 | 96.9 | 92.2 | 91.9 |
| (T) | Turing ULR v6 | 90.9 | 97.5 | 93.6 | 92.3 | 96.7 | 92.5 | 92.1 |
| (T) | Vega v1 | 91.1 | 97.9 | 92.4 | 92.6 | 96.7 | 92.2 | 91.9 |
| (T) | Turing ULR v5 | 91.1 | 97.6 | 94.1 | 91.7 | 97.9 | 92.6 | 92.4 |
| (T) | SALSA | 90.9 | 97.9 | 94.8 | 91.1 | 97.1 | 92.7 | 92.0 |

Tables 2 and 3 of the same paper (test accuracy; † GatorTron-large for MedNLI, GPT-4 for MedMCQA, BERT-MRP for HateXplain):

| | AG News | IMDb | Yelp-5 | MedNLI | MedMCQA | HateXplain |
|---|---|---|---|---|---|---|
| Zero Shot | 88.8 | 95.2 | 62.7 | 83.4 | 70.3 | 51.5 |
| XLNet / SOTA† | 95.5 | 96.8 | 72.9 | 90.2† | 73.6† | 70.4† |
| SALSA | 95.9±0.1 | 97.6±0.1 | 74.2±0.2 | 91.3±0.4 | 74.1±0.3 | 71.8±0.4 |

Two readings matter for Jigsaw. First, the readout alone, with no fine-tuning, already beats open-ended generation (RTE 90.6 vs 86.3 zero-shot), so the logit is a better classifier than the model's own written answer. Second, **HateXplain**, the closest thing to rule moderation, is where LoRA matters most: zero-shot 51.5, fine-tuned 71.8. A moderation rule is a decision boundary the base model does not share with the moderator, and training moves it 20 points. That is the paper-level argument for test-time training in this competition. The paper's settings are far from Kaggle's: 70B, LoRA r = 8, alpha 16, 6 epochs, 8x H100, runs of 1 to 36 hours, and "no hyperparameter optimization was conducted".

The paper's only prompt ablation, Table 5, asks which tokens should stand for the classes (RTE, mean ± std over 5 runs):

| Mapping Strategy | Zero-Shot | Finetuned |
|---|---|---|
| Numerical | 90.6 | 95.1 ± 0.4 |
| Reverse Numerical | 89.1 | 94.4 ± 0.2 |
| Alphabetical | 91.3 | 94.5 ± 0.3 |
| Reverse Alphabetical | 90.2 | 94.2 ± 0.3 |
| Semantic | 85.5 | 95.4 ± 0.7 |
| Reverse Semantic | 44.7 | 94.0 ± 0.2 |
| Mean | 81.9 ± 18 | 94.9 ± 0.5 |

(The fine-tuned mean is as the paper prints it; its six rows average 94.6.)

The surprising row is Reverse Semantic: mapping "entailment" to the word meaning the opposite collapses zero-shot accuracy to 44.7, worse than chance, yet after fine-tuning it lands at 94.0, within about one point of every other mapping. Fine-tuning erases the token choice; zero-shot it matters enormously. That is why Berdichevsky could use bare "0"/"1" while Flash and others used "Yes"/"No": once a LoRA is trained, the label tokens are nearly interchangeable.

**Few-shots as labels, soft targets. What:** the four example columns of every row, from **both test.csv and train.csv**, are melted into labelled rows (positive_example_* gets 1, negative_example_* gets 0) and concatenated with the train bodies. Subreddit is dropped ("misleading"). Rows are grouped by (rule, body); the hard label is the mode and the training target `score` is the **mean**, the fraction of times that text was labelled a violation. **Why it worked here:** the same comment often appears several times with conflicting labels, so a hard 0/1 target trains the model to be confidently wrong half the time. The mean turns conflict into calibrated uncertainty, which is all AUC needs. **Assessment:** no ablation isolates the soft target, so its share of the gain is not published. It is cheap, it never hurts, and in real moderation work, where three moderators disagree on the same comment, it is the honest target.

**GCE loss. What:** the writeup says Generalized Cross-Entropy (Tsallis) with $q = 0.955$, "chosen based on local CV and public LB sampling". As coded, it is:

$$
\mathcal{L} = \frac{1}{t}\Big(1 - s\,p_1^{\,t} - (1-s)\,p_0^{\,t}\Big), \qquad t = q - 1 = -0.045
$$

with $s$ the soft target and $p_1, p_0$ the softmax over the "1" and "0" logits. **Why it might work here:** labels are noisy, and the textbook motivation for GCE is a loss that stops chasing mislabeled rows. **What it bought:** see the single-stage table below, +0.00004 private on the 14B, +0.00106 public. **Assessment:** worth checking the sign. With $t$ negative, this is *not* the bounded, noise-robust form of Zhang and Sabuncu, $(1 - p^{q})/q$. I evaluated both for a positive row ($s = 1$): at $p_1 = 0.9$ the coded loss is 0.1056 vs cross-entropy 0.1054; at $p_1 = 0.1$ it is 2.4261 vs 2.3026; at $p_1 = 0.01$ it is 5.1171 vs 4.6052. The bounded form would give 1.0342 at $p_1 = 0.01$. So the shipped loss is cross-entropy with a slightly *heavier* penalty on confident mistakes, the opposite of noise robustness, which explains why it was indistinguishable from CE on private. The author is candid about this: dataloader seed alone moves AUC by about **0.002**, and "Gains below that threshold (including from GCE) are hard to claim as statistically significant."

The loss, verbatim from the [solution notebook](https://www.kaggle.com/code/rusalmighty/jigsaw-4th-place-solution) (cell 4, `jigsaw_training.py`; Kaggle notebooks are Apache 2.0):

```python
        # Build a remap table: vocab_id -> class_index (0..K-1), others -> -100 (ignore)
        target_ids = torch.as_tensor(TARGET_TOKENS_IDS, device=device, dtype=torch.long)
        K = target_ids.numel()

        # remap has length vocab_size; fill with -100
        remap = torch.full((shift_logits.size(-1),), -100, dtype=torch.long, device=device)
        remap[target_ids] = torch.arange(K, dtype=torch.long, device=device)

        # Avoid indexing with -100: clamp negatives to 0 for the take, then restore ignore
        pad_mask = shift_labels.eq(-100)
        shift_labels_safe = shift_labels.clamp_min(0)
        mapped_labels = remap[shift_labels_safe]
        mapped_labels[pad_mask] = -100  # keep padding ignored

        # Now slice logits down to the K classes
        shift_logits_K = shift_logits.index_select(dim=-1, index=target_ids)


        nonpad_mask = shift_labels.ne(-100) 
        keep_idx = nonpad_mask.nonzero(as_tuple=True)
        logits_kept = shift_logits_K[keep_idx]  # shape: (N_kept, K)
        log_probs = F.log_softmax(logits_kept, dim=-1)
        probs = log_probs.exp()
        t=Q-1
        loss = 1/t*(1-scores*probs[:,1]**t-(1-scores)*probs[:,0]**t).mean()
```

- `target_ids`, `K`: the vocabulary ids of "0" and "1", so K = 2.
- `remap` block: a vocab-sized lookup that sends "0" to class 0, "1" to class 1, everything else to the ignore index -100. In this script only the single answer token before the final `<|im_end|>` is supervised (`custom_train_on_last_response_token`), so one position per row survives.
- `index_select(..., index=target_ids)`: throws away the other ~150k vocabulary logits; the model is now a two-way classifier.
- `nonpad_mask` / `keep_idx`: keep the one supervised position per row.
- `log_softmax` then `exp`: the two-way probabilities $p_0, p_1$.
- `t=Q-1` and the last line: the loss above, with `scores` as the soft target. Note `mapped_labels` is computed but unused; the target is `scores`, not the token label.

**Prompt and KV cache. What:** the writeup template puts the rule first and the comment last, then pre-fills the assistant turn with an empty `<think>\n\n</think>` and `<ANSWER>`, so the very next token is the answer. Inference is **batched by rule** (the notebook sorts the test frame by `rule`), and vLLM runs with `enable_prefix_caching=True`. **Why it worked here:** with only 6 test rules and ~55,000 rows, every row of a rule shares the same long prefix (instruction plus rule text). Sorted, that prefix is computed once and reused from the KV cache; only the comment and the pre-fill are new work. On two T4s with a 14B model, that is the difference between fitting in 12 hours and not. **The catch, from the notebook:** that layout is the **Stage-2 (14B)** prompt only. The Stage-1 4B prompt is ordered the other way: comment first, rules second, question last, with `/no_think`. The writeup's note: for the smaller 4B, "moving the instruction to the end produced a very small improvement, below statistical significance."

![The two Dream Team prompts drawn side by side: the 4B prompt with the comment first and the question last, the 14B prompt with instruction and rule as a shaded shared prefix and the comment last, both ending in a pre-filled ANSWER tag, and a worked readout P(0) 0.18, P(1) 0.82 giving score 0.82](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-25.webp)

Look at where the shaded region ends. In the 14B prompt everything above the comment is identical for every row of a rule, so it is cached; in the 4B prompt the comment comes first, so nothing after the system turn can be shared. The readout numbers in the figure are illustrative; the mechanism, score = 1 minus P("0") over the two allowed tokens, is the notebook's.

**Assessment:** the KV-cache trick is the most transferable idea in this solution. Any production moderation system scores many comments against few rules; put the rule in the prefix and you pay for it once. The prompt-order choice itself is noise-level, by the author's own measurement.

The inference call, verbatim (same notebook, cell 8, `infer_with_vllm.py`, Apache 2.0; `...` marks omitted lines):

```python
    engine = LLMEngine.from_engine_args(EngineArgs(
        model= BASE_MODEL,   # or another AWQ HF model
        enable_lora=True,
        max_lora_rank=32,
        trust_remote_code=True,
        enforce_eager=True,
        max_model_len=max_seq_length,
        dtype="half", # kv_cache_dtype="fp16",
        tensor_parallel_size=2,  # required: disable tensor parallel
        enable_prefix_caching=True,  
    ))
    ...
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=1,
        logprobs=len(TARGET_TOKENS),
        allowed_token_ids=target_token_ids
    )
    ...
    df = pd.read_csv(CSV_PATH_TEST)
    df_sorted = df.sort_values("rule")
    ...
            prob = np.exp(result.logprobs[0][target_token_ids[0]].logprob)  # token index 15 assumed
            lz = prob
            lo = 1 - prob
            rule_violations.append(lo)
```

- `enable_lora=True, max_lora_rank=32`: the base model is served once and the trained LoRA adapter is attached, matching the training rank of 32.
- `dtype="half"`, `tensor_parallel_size=2`: fp16 on T4 (no bf16), the model split across both GPUs. The inline comment "required: disable tensor parallel" is stale; the value is 2.
- `enable_prefix_caching=True`: the shared rule prefix is reused across rows.
- `max_tokens=1, logprobs=len(TARGET_TOKENS), allowed_token_ids=...`: generate exactly one token, constrained to "0" or "1", and return both log-probabilities.
- `df.sort_values("rule")`: groups rows by rule so consecutive prompts hit the cache.
- Last four lines: `prob` is P("0"), the score is `1 - prob`. Because only two tokens are allowed, that equals P("1").

**Two stages with uncertain pseudo-labels. What:** Stage 1 trains a LoRA on **Qwen3-4B-Instruct-2507** and scores the test set. The test rows whose Stage-1 probability is closest to 0.5 become **soft pseudo-labels**, with the Stage-1 probability as their target: **~8,000 per the writeup, 6,000 in the published notebook** (`FIRST_STAGE_PSUDO_LABELS = 6000`). Stage 2 trains a LoRA on **Qwen3-14B AWQ** on the original data, a full duplicate of it (`upsample_ratio = 1.0`, so originals are seen twice), plus the pseudo-labelled rows once. The two stages are then blended with the **larger weight on Stage 2**: the writeup says "0.8 : 0.2", the published notebook merges `submission2.csv` (14B) and `submission1.csv` (4B) at **0.7 : 0.3**. **Why it worked here:** the writeup's rationale is that pseudo-labels "do not add new external knowledge; they anchor relative scores among test samples." AUC is decided by the pairs a model mis-orders, and those sit near the decision boundary, which is exactly where the uncertain rows are. Training the 14B on the 4B's hedged opinion of those rows pulls the two models' rankings together where they matter, and the blend then averages two views that already agree on the easy rows.

![Illustrative Stage-1 score histogram with the 8,000 most uncertain rows sent to Stage 2, beside private AUC from 0.91874 to 0.9286](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-11.webp)

The histogram is schematic; the selected band is the strip around 0.5. Read the right panel as the payoff ladder from the tables below.

The selection, verbatim (same notebook, cell 3, `jigsaw_common.py`, Apache 2.0):

```python
    if SUB_PATH is not None and os.path.exists(SUB_PATH):
        print("found submission source")
        sub_df = pd.read_csv(SUB_PATH)
        # Left-merge keeps all test rows; adjust to "inner" if you want only intersecting row_ids
        merged = df.merge(sub_df, on="row_id", how="left")
        # Keep only the requested columns that are present
        wanted = ["body", "rule", "rule_violation"]
        final_cols = [c for c in wanted if c in merged.columns]
        df_eval = merged[final_cols]
        df_eval["score"] = df_eval["rule_violation"]
        
        df_eval = df_eval.sort_values(
            "rule_violation",
            key=lambda s: (pd.to_numeric(s, errors="coerce") - 0.5).abs(),
            ascending=True,
            na_position="last",
        )
        df_eval = df_eval.head(FIRST_STAGE_PSUDO_LABELS)
        print(f"new records {len(df_eval)}")

        dupes = df_final.sample(frac=upsample_ratio, random_state=43)

        df_final = pd.concat([df_final,dupes,df_eval], ignore_index=True)
```

- `SUB_PATH`: Stage 1's `submission1.csv`; the block only runs in Stage 2.
- `merge(... on="row_id")`: attaches the Stage-1 probability (`rule_violation`) to each test row.
- `df_eval["score"] = ...`: the soft target is the Stage-1 probability itself, not a rounded 0/1.
- `sort_values(key=|p - 0.5|, ascending=True)`: most uncertain first.
- `head(FIRST_STAGE_PSUDO_LABELS)`: keep 6,000 in this version.
- `dupes` / `concat`: originals twice, pseudo-labels once.

Two forum questions under the writeup stayed **unanswered**: why the most uncertain rather than the most confident rows, and how Unsloth trains an AWQ checkpoint at all. The notebook loads the 14B-AWQ path through Unsloth's `FastLanguageModel` with `load_in_4bit=False`; whether the AWQ weights are trained as-is or dequantised is not published. AWQ was preferred over GPTQ because "in my experience, AWQ preserves model capability per bit better", the author's prior, not a measured ablation. 32B was not pursued for the time budget.

**Configs and budget**, from the notebook. Both stages: Unsloth `FastLanguageModel` launched with `accelerate` on 2x T4 in fp16 (rank 1 sleeps 60 s to dodge "bugs in unsloth patching while running in multiprocess"); LoRA **r = 32, alpha = 16, dropout 0.05** on q/k/v/o/gate/up/down; **1 epoch, lr 3e-4**, linear schedule, 5 warmup steps; batch 4 per device x 4 accumulation x 2 GPUs = **effective 32**; `paged_adamw_8bit`, weight decay 0.01. Max length 1028 for Stage 1, 1024 for Stage 2. A per-rule weight column (test/train rule frequency) is computed but "Haven't used this at the end". GPU hours and wall-clock per stage are not published.

**The ablations.** Source: [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613473), "Single-stage results":

| Model | Private | Public |
|---|:-:|:-:|
| Qwen-3 4B + GCE | 0.91874 | 0.92482 |
| Qwen-3 14B + GCE | 0.92313 | 0.92909 |
| Qwen-3 14B + CE | 0.92309 | 0.92803 |

And "Final results":

| System / Ablation | Private | Public |
|---|:-:|:-:|
| **Winning solution (blend 0.8 / 0.2)** | **0.9286** | **0.93382** |
| No blend (Stage-2 only) | 0.9264 | 0.93111 |
| Qwen-3 4B (single stage) | 0.91874 | 0.92482 |
| Qwen-3 14B (single stage) | 0.92313 | 0.92909 |
| Two stages with Qwen-3 4B | 0.92239 | 0.92642 |
| Qwen-3 4B (single stage) and Qwen-3 14B (single stage) blend | 0.92469 | 0.92921 |

![Dot chart of Dream Team's private AUC for six systems, from Qwen-3 4B single stage at 0.91874 to the final blend at 0.92860, with a grey 0.002 seed-noise band and the GCE vs CE pair at 0.92313 and 0.92309 overlapping](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-24.webp)

Read the chart from the bottom up, and compare every gap to the grey band. GCE vs CE sits entirely inside it; the 4B to 14B jump (+0.0044) and the plain blend to two-stage blend jump (+0.0039) are each about twice the band.

What carries the gain, in private AUC:

- **Model size**, 4B to 14B: +0.00439. Real and the cheapest step.
- **Two stages vs a plain blend of the same two models**: 0.9286 vs 0.92469, **+0.00391**. This is the pseudo-label effect, and it is the "~0.004 AUC gain" the author calls "decisive for rank here". It was: 4th at 0.92860 vs 5th at 0.92855.
- **Pseudo-labels with the 4B as both teacher and student**: 0.92239 vs 0.91874, +0.00365. The idea works without the bigger model, so it is not just distillation from size.
- **Blending Stage 2 back with Stage 1**: 0.9286 vs Stage-2 alone 0.9264, +0.0022. About one seed-noise unit; plausible, not proven.
- **GCE vs CE**: +0.00004 private, inside noise, as the author says.

The public column over-states GCE (+0.00106) and under-states nothing else, a small warning about "public LB sampling" as a tuning signal.

**Assessment:** Dream Team's result is two real effects stacked: a 14B instead of a 4B (about +0.0044) and uncertainty-band pseudo-labelling (about +0.004), on top of the same Yes/No-logit LoRA recipe most of the top 10 used. The pseudo-label stage is the idea to steal: it costs one extra training run, it needs no extra data, and the ablation shows it helps even 4B to 4B. Its fragility is that it uses the test set twice, so a wrong Stage 1 is amplified, and with 6,000 vs 8,000 rows and 0.7 vs 0.8 weights differing between writeup and code, the exact settings are clearly not sharp optima. Classic pseudo-labelling keeps the most *confident* test rows; Dream Team keeps the *uncertain* band, which targets AUC's mis-ranked pairs directly, though no ablation compares the two and the author never answered the forum question asking why. GCE and prompt order are noise. SALSA as a name is a clean description of the readout, and the paper's HateXplain row (51.5 to 71.8) is the best single argument in this post for why moderators' rules need training, not prompting.

### 5th: Flash, a paradigm-diverse ensemble

Flash (ivanisaev, benbla, raki21, cnumber, kishanvavdara) finished **2nd public (0.93472), 5th private (0.92855)** on the [leaderboard](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/leaderboard), 0.00005 behind Dream Team. Kishan Vavdara wrote the [5th place writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/5th-place-solution-diverse-ensemble) (no comments) and published the [full final notebook](https://www.kaggle.com/code/kishanvavdara/5th-place-solution-diverse-ensemble) plus a standalone [Qwen2.5-32B similarity-sampling notebook](https://www.kaggle.com/code/kishanvavdara/qwen2-5-32b-simliarity-based-sampling). No repo, paper or talk exists. Where the writeup and the code disagree, the code is quoted below. Preprocessing: drop subreddit ("noisy/unstable"), drop exact duplicates (train falls under 10k rows, "no measurable drop on lb"); validation: "trust public LB".

They stacked *paradigms* rather than LLMs: **seven** components, not four families. Source: [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/5th-place-solution-diverse-ensemble) component table (runtime is end to end on their 2x T4 setup); the final row is from the leaderboard, not the writeup:

| Model | Public LB | Private LB | Runtime |
|---|---|---|---|
| LLaMA-3.1 8B Instruct (TTT) | 0.92084 | 0.92618 | ~130 min |
| Qwen-3 8B (TTT) | 0.91971 | 0.92314 | ~130 min |
| Triplet + FAISS (public, improved) | 0.90082 | 0.91131 | ~70 min |
| 6x Embedding models, LR + kNN (per-rule) | 0.90067 | 0.90976 | ~90 min |
| DeBERTa (public training recipe) | 0.90149 | 0.90767 | ~45 min |
| DeBERTa NLI (custom) | 0.89853 | 0.90636 | ~90 min |
| Qwen-32B (inference-only, similarity sampling) | 0.89065 | 0.89671 | ~300 min |
| **Final ensemble** | **0.93472** | **0.92855** | |

![Public and private AUC for Flash's components by paradigm, Llama-3.1-8B best at 0.92618 private, blend at 0.92855](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-12.webp)

Interpretation: the blend beats the best single model by **+0.00237 private**, a little over one seed-noise unit, and by +0.0139 public. Every component scored *higher* private than public (Llama +0.00534), yet the blend fell 0.00617 from public to private: the blend weights were fitted on the public leaderboard, and that is where they over-fitted. The four non-LLM members span **0.90636 to 0.91131** private, the best of them being the improved public Triplet + FAISS notebook.

**TTT Llama-3.1-8B and Qwen3-8B. What:** both fine-tuned in the notebook on train.csv plus the test file's few-shot examples melted into labelled rows, deduplicated on (rule, body, label), capped at 30,000. The code loads both bases in **4-bit NF4 (QLoRA) with fp16 compute** and launches with **accelerate + DeepSpeed ZeRO-2** on two processes (the writeup describes it as fp16 DDP). LoRA **r = 256, alpha = 32, dropout 0.0**, all 7 projections, 2 epochs, batch 2 x accumulation 4 x 2 GPUs = 16, `paged_adamw_8bit`, max length 512. Llama: lr 2e-4, cosine, warmup 10%. Qwen3-8B: **lr 1e-4, linear, warmup 2%**. Inference: vLLM TP = 2, prefix caching, one token constrained to {Yes, No}, score = Yes log-prob; over-long rows trim only the comment. Prompt: "You are a expert Reddit Moderator ... Only respond Yes/No." then `<Rule>`, `<Comment>`, `Answer:`. **Why it worked here:** the same test-time-training lever as every top team; these two are the blend's strongest members. **Assessment:** the Llama 8B at r = 256 (0.92618 private) beats Dream Team's 14B single stage at r = 32 (0.92313), so Flash did not lose 4th on single-model strength; the gap between the two teams' finals (0.00005) is decided entirely by what each stacked on top. The writeup gives no rank ablation, so whether r = 256 matters is not published.

**Embedder stack. What:** six embedders (E5 base and large, Qwen3-Embedding-0.6B, BGE small, a "BGE large" slot whose path is actually `bge_base`, GTE large) with per-rule heads fit **only on the test file's few-shot examples**: near-duplicate down-weighting (cosine above 0.95, or 0.97 for rules with under 20 examples), 6-fold CV, logistic regression over 31 C values from 0.03 to 50, distance-weighted cosine kNN (the writeup says K = 10 to 15; the full-run grid in code is 1 to 80), best setting per model and rule, head blend 0.7 LR + 0.3 kNN, then a simplex weight search over the 6 models per rule. **Why it worked here:** a few hundred labelled examples per hidden rule are plenty for a linear head on frozen embeddings, and it errs differently from a generative logit. **Assessment:** 0.90976 private for ~90 minutes, effective weight 0.1092. A cheap, honest per-rule baseline, and the closest of the seven to what a moderation team could run per community.

**DeBERTa NLI with test-time training. What:** premise = comment, hypothesis "This comment violates the rule: {rule}." plus 7 paraphrases (8 hypotheses in total, scores mean-pooled), entailment read as violation. Per rule, the model is test-time trained on that rule's few-shot examples upsampled to ~25,000 pairs, balanced to about 50/50 with a 32x cap, for 2 epochs at lr 7e-5, training **only biases, the classifier head and LayerNorms**. The code adds a detail the writeup omits: **10% auxiliary negatives** drawn from other rules' comments. And it loads **`deberta-v3-base-zeroshot-v2.0`**, while the writeup says large. **Why it worked here:** the NLI model already knows "violates" as an entailment relation, so a few thousand free parameters suffice to adapt it per rule without forgetting.

The training scope, verbatim from the [final notebook](https://www.kaggle.com/code/kishanvavdara/5th-place-solution-diverse-ensemble) (cell 8, `deberta_nli_zeroshot.py`; Apache 2.0):

```python
def make_model(scope: str):
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(DEVICE)
    # freeze all
    for p in model.parameters(): 
        p.requires_grad = False
    # biases
    if scope in ("bias", "bias+head+ln", "bias+head", "bias+ln"):
        for n, p in model.named_parameters():
            if "bias" in n: 
                p.requires_grad = True
    # classifier head
    if scope in ("bias+head+ln", "bias+head", "head-only"):
        for n, p in model.named_parameters():
            if ("classifier" in n or "score" in n):
                p.requires_grad = True
    # LayerNorms
    if scope in ("bias+head+ln", "bias+ln"):
        for n, p in model.named_parameters():
            if ("LayerNorm" in n or "layer_norm" in n):
                p.requires_grad = True

    ent, neg, is_binary = detect_label_indices(model.config)
    return model, ent, neg, is_binary
```

- Lines 2 to 4: load the zero-shot NLI checkpoint and freeze every weight.
- `bias` block: unfreeze all bias vectors (BitFit-style).
- `classifier` block: unfreeze the 3-way entailment head.
- `LayerNorm` block: unfreeze normalisation scales and shifts. The run uses `SCOPE="bias+head+ln"`, so all three apply.
- `detect_label_indices`: finds the entailment and contradiction indices; the score is entail / (entail + contradiction).

**Assessment:** 0.90636 private, the weakest non-32B member, but weighted 0.1092 because it anchors the base of the stack. A tidy, cheap per-rule adapter; nobody published an ablation of the scope choice.

**Qwen2.5-32B with example ordering. What:** Qwen2.5-32B-Instruct GPTQ-int4 plus a LoRA (checkpoint-420) trained on official data with fuumin621's public [training notebook](https://www.kaggle.com/code/fuumin621/qwen2-5-lora-finetune-baseline-training); no test-time training. The four few-shot examples of each row are embedded with Qwen3-Embedding-0.6B and compared with the query (rule plus comment). The writeup calls it "asymmetric selection", but the code keeps **all four examples** and changes only their **order**: most similar positive first, least similar negative first, with fallback to the original order if the best positive similarity is under 0.2 or the chosen negative's is above 0.8. Notebook: "Score: 0.890 -> +0.006 improvement over vanilla LLM baseline".

![A worked Flash prompt for one query comment: two positive examples with similarities 0.71 and 0.34 and two negative examples with similarities 0.62 and 0.18, reordered so the 0.71 positive and the 0.18 negative come first, with the 0.2 and 0.8 fallback thresholds drawn as gates](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-26.webp)

The similarities in the figure are illustrative; the rule (argmax positive, argmin negative, thresholds 0.2 and 0.8, nothing dropped) is the code's. Look at which example ends up adjacent to the instruction in each pair.

Verbatim (same notebook, cell 10, `qwen_32b_inference.py`, Apache 2.0; `...` marks omitted lines):

```python
        # Calculate similarities
        pos_similarities = (query_embedding @ pos_embeddings.T).squeeze().cpu().numpy()
        neg_similarities = (query_embedding @ neg_embeddings.T).squeeze().cpu().numpy()
        ...
        # STRATEGY A: ASYMMETRIC SELECTION
        # Positive: MOST similar (clear violation patterns)
        best_pos_idx = np.argmax(pos_similarities)
        remaining_pos_idx = 1 - best_pos_idx
        
        # Negative: LEAST similar (diverse boundary cases)
        best_neg_idx = np.argmin(neg_similarities)  # KEY CHANGE: argmin instead of argmax
        remaining_neg_idx = 1 - best_neg_idx
        
        # Quality checks with different thresholds
        pos_threshold = 0.2  # Minimum threshold for positive similarity
        neg_threshold = 0.8  # Maximum threshold for negative similarity (we want dissimilar)
        
        # If positive similarity is too low, use original order
        if pos_similarities[best_pos_idx] < pos_threshold:
            best_pos_idx, remaining_pos_idx = 0, 1
        
        # If negative similarity is too high (too similar), use original order
        if neg_similarities[best_neg_idx] > neg_threshold:
            best_neg_idx, remaining_neg_idx = 0, 1
```

- First two lines: dot products of the query embedding with the two positive and two negative example embeddings.
- `argmax` / `1 - best_pos_idx`: with exactly two positives, the other index is the "remaining" one; both are kept.
- `argmin` on negatives: the least similar negative goes first.
- Threshold blocks: if the signal is weak (best positive under 0.2) or the negatives are too close (above 0.8), fall back to the file's order.

**Assessment:** +0.006 is the one ablation the team published, on a model that still finished last of the seven (0.89671 private) at the highest cost (~300 minutes). Its value in the blend is diversity: effective weight 0.168, the second largest. Without test-time training, even a 32B trails 8B models that trained on the test examples, which is the competition's central lesson in one row.

**The blend. What:** each component is rank-normalised **per rule** to [0, 1], then stacked "as you go": start 50/50 embeddings and DeBERTa-NLI, then mix in each next model at a fixed ratio, down-weighting everything before it. Verbatim (same notebook, cell 25, Apache 2.0; the stale comments "Qwen-1.7B" and "Qwen-4B ... 10%" are in the original):

```python
def rank01(s: pd.Series) -> pd.Series:
    """Rank normalize to [0, 1] range"""
    r = s.rank(method="average")
    return (r - r.min()) / (r.max() - r.min() + 1e-12)
...
m["r_emb"] = m.groupby("rule")["emb"].transform(rank01).astype(np.float32)
...
# Base: 50-50 emb–deb
final = 0.5 * m["r_emb"] + 0.5 * m["r_deb"]
# Add FAISS Triplet: 30%
final = 0.7 * final + 0.3 * m["r_faiss"]
# Add Qwen-32B: 35%
final = 0.65 * final + 0.35 * m["r_qwen32b"]
# Add DeBERTa Public: 20%
final = 0.8 * final + 0.2 * m["r_deb_pub"]
# Add Qwen-1.7B: 20%
final = 0.8 * final + 0.2 * m["r_qwen3_8b"]
# Add Qwen-4B on top: 10%
final = 0.75 * final + 0.25 * m["r_llama_8b"]
...
final = np.clip(final.to_numpy(np.float32), 1e-6, 1-1e-6)
```

- `rank01`: average ranks scaled to [0, 1]; ties share a rank.
- `groupby("rule").transform(rank01)`: normalisation is per rule, which is free under column-averaged AUC and puts every model on the same scale within a rule.
- Each `final = a * final + b * m[...]` line: a new member enters at weight b, and every earlier member shrinks by factor a.
- Last line: clip away exact 0 and 1.

Multiplying the factors out gives the effective weights (my arithmetic from the code; they sum to 1.0). The notebook's markdown lists different percentages, and the code is what ran:

| Component | Private AUC | Effective weight (code) | Weight claimed in notebook markdown |
|---|---|---|---|
| Embedding LR + kNN | 0.90976 | 0.1092 | ~14.6% |
| DeBERTa NLI | 0.90636 | 0.1092 | ~11.7% |
| FAISS triplet | 0.91131 | 0.0936 | ~8.2% |
| Qwen-32B | 0.89671 | 0.1680 | ~9.6% |
| DeBERTa public | 0.90767 | 0.1200 | ~5.5% |
| Qwen-3 8B | 0.92314 | 0.1500 | ~5.5% |
| Llama-3.1 8B | 0.92618 | 0.2500 | ~44.9% |

The two LLMs that trained on the test examples carry only **0.40** of the weight between them; the five weaker members carry 0.60. That is a deliberate bet on diversity over strength, and the 0.00237 private lift says the bet paid, modestly.

**A note on probing.** c-number, a Flash member, opened the forum thread ["LB probing the hidden rules"](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/604092), estimating about 2 characters of a hidden rule per submission; Kishan replied on 2025-09-07, "No, I haven't tried probing yet." The 5th-place writeup and notebook make **no mention** of probed rules or synthetic data, so nothing ties the result to probing.

**Assessment:** Flash is the clearest test in this competition of "diversity vs strength". Seven paradigms, five of them 0.015 to 0.03 AUC below the best LLM, blended to +0.00237 over that LLM, landing 0.00005 behind a solo entrant who used two Qwen models and one good pseudo-label idea. The paradigm-diverse stack sums to 855 minutes of component runtime on 2x T4 per the table, against Dream Team's two LoRA runs, and its weights, tuned to the public board, cost 0.006 on the way to private. What transfers to real moderation work is the cheap end: per-rule embedding heads and a BitFit-style NLI adapter trained on a handful of moderator-labelled examples. The 32B ordering trick is a nice prompt-engineering result (+0.006) that a trained 8B makes irrelevant.

### 6th: ducnh279, Deep Mutual Learning

Duc Nguyen Huu (ducnh279, solo) finished 6th with a public / private score of **0.93237 / 0.92781**. His [writeup, "Online Distillation via Deep Mutual Learning"](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/6th-place-solution) is short, but the [final submission notebook](https://www.kaggle.com/code/ducnh279/6th-place-solution-deep-mutual-learning) (Apache 2.0) holds the full training script, three inference scripts and the blend, and an [older two-peer dev notebook](https://www.kaggle.com/code/ducnh279/dml-qwen3-14b-qwen2-5-14b) shows the experiment that convinced him. No GitHub repo exists for this competition; the two notebooks are the code.

#### The idea: distillation without a teacher

**What.** [Deep Mutual Learning](https://arxiv.org/abs/1706.00384) (Zhang et al., 2017) trains a cohort of peer models at the same time. Each peer gets the usual cross-entropy to the label plus a KL term that pulls its predicted distribution toward the other peers' predictions ([distillation background](/blog/machine-learning/edge-ai/knowledge-distillation-fundamentals)). Nobody is the teacher; everyone teaches everyone, online, on the same batch.

**Why it worked here.** The writeup gives three reasons why ordinary distillation was off the table:

1. Two 16 GB T4s leave no room for a teacher bigger than the 14B student.
2. Offline distillation would mean training the teacher on train.csv, which covers "only 2 out of the 6 known rules". The teacher would never have seen the four hidden rules, so its soft labels on them would be guesses.
3. Even where a teacher existed, its softmax was "extremely sharp, almost identical to one-hot labels. Applying temperature scaling to soften them is ineffective." Soft labels that are one-hot carry no extra information.

DML sidesteps all three. Every peer trains *inside* the submission notebook on the hidden rules' own examples, so the soft targets come from models that have seen those rules, and the targets are soft because the peers are mid-training and disagree.

![Three peers joined by cross-entropy and two-way KL arrows, beside Qwen3-14B rising from 0.921 to 0.925 private](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-13.webp)

The left half is the training loop: each peer pays cross-entropy to the label and KL toward the others. The right half is the payoff on the strongest peer, Qwen3-14B, 0.921 private trained alone and 0.925 trained in the cohort.

#### The ablation that justified it

All three tables below are verbatim from the [6th-place writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/6th-place-solution). First, the early single-model baseline:

| Model | Public Score | Private Score |
|-------|--------------|---------------|
| Qwen3-14B | 0.925 | 0.921 |

Then the two-peer experiment (Qwen3-14B with Qwen2.5-14B-Instruct as its peer):

| Training Type | Model | Public Score | Private Score |
|---------------|-------|--------------|---------------|
| Independent   | Qwen3-14B | 0.925 | 0.921 |
| Independent   | Qwen2.5-14B-Instruct | 0.923 | 0.919 |
| DML           | Qwen3-14B | **0.929** | **0.925** |
| DML           | Qwen2.5-14B-Instruct | **0.929** | **0.924** |

And the ensembles of those two peers:

| Ensemble Type | Public Score | Private Score |
|---------------|--------------|---------------|
| DML models | **0.932** | **0.9271** |
| Independently trained models | 0.929 | 0.925 |

In a forum reply he restated the comparison in one table ([topic 613150](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/6th-place-solution), reply to nikitababich):

| Model | Public Score | Private Score | Notes |
|---|---|---|---|
| Qwen3-14B (trained separately) | 0.925 | 0.921 | |
| Qwen2.5-14B (trained separately) | N/A | N/A | Not submitted individually |
| Ensemble: Qwen3-14B + Qwen2.5-14B | 0.929 | 0.925 | Ensemble of separately trained models |
| Ensemble: Qwen3-14B + Qwen2.5-14B | 0.932 | 0.927 | Ensemble of DML models |

His own summary: "using DML gives around +0.003 on Public and +0.002 on Private compared to ensembling the same models trained separately." Note the source conflict: the writeup lists the independent Qwen2.5-14B at 0.923 / 0.919, while this reply says it was never submitted alone. Treat the Qwen2.5 single-model row as unconfirmed.

**Reading the numbers.** The single-model jump is the big one: +0.004 private for Qwen3-14B, twice the roughly 0.002 AUC seed noise in this competition, and the DML peer alone (0.925) already matches the ensemble of two independently trained models (0.925). That is the real finding: mutual learning puts most of an ensemble's benefit *inside each member*. The ensemble-over-ensemble gain is smaller, +0.002 private (0.925 to 0.927), right at the noise floor on its own. The two results are consistent: if each peer has already absorbed the other's view, averaging them adds less. Then the final cohort, three peers, reached **0.93237 / 0.92781**, about +0.0007 private over the two-peer DML blend, again inside noise. The lift that matters is the first one.

#### Why three peers, and which three

**What.** The final cohort was **Qwen3-14B, Qwen3-8B and Qwen3Guard-Gen-4B**, all trained simultaneously, not pairwise. Qwen3-8B is the hybrid instruct checkpoint, not the base model (the base is attached to the notebook as a dataset but not loaded).

**Why.** The writeup's reasoning: co-training "can introduce correlations in the models' errors. Since diversity is crucial ... 2 days before the deadline, I decided to create a cohort of 3 models." In a comment he adds that "the larger the number of models in the DML cohort, the better the ensemble performance", which is section 2.3 of the DML paper. This is a stated rationale, not a measured finding: no two-peer versus three-peer ablation on the same backbones was published. He also tried weighted DML, where peers trust each other unequally, and it "performed worse than symmetric DML (with lambda_kl = 1)"; his advice is to keep peers of roughly balanced capacity.

**Assessment.** A 4B guard model next to a 14B is not balanced capacity, which sits a little awkwardly with his own advice; the 0.2 blend weight he gives it suggests he knew. Its value is more plausibly diversity of pre-training (a safety classifier) than strength, the same intuition 7th place followed with ShieldGemma.

#### The code: a classification head and a three-way KL

**Configs and budget**, from the final notebook:

| Setting | Value |
|---|---|
| Backbone loading | `AutoModel` (no lm_head), bitsandbytes 4-bit NF4, double quant, fp16 compute |
| LoRA | r = 8, alpha = 16, dropout 0, all linear layers |
| Head | new `nn.Linear(hidden, 2, bias=False)` on the last token |
| Optimiser | AdamW, lr 2e-4 for head and backbone, weight decay 0.01, cosine, no warmup |
| Batch | 2 x grad-accum 4 (effective 8), clip 10.0, fp16 autocast, seed 252 |
| Epochs | 2 (final), 3 (two-peer dev notebook) |
| Max length | max over the three tokenizers of the 99th-percentile prompt length |
| DML weight | lambda = 1, no temperature |
| Blend | 0.5 Qwen3-14B + 0.3 Qwen3-8B + 0.2 Qwen3Guard-Gen-4B (probability average; dev notebook 0.5 / 0.5) |

The model wrapper, verbatim from the [final notebook](https://www.kaggle.com/code/ducnh279/6th-place-solution-deep-mutual-learning) (Apache 2.0; one elided line marked):

```python
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16
        )
        # ... (backbone = AutoModel.from_pretrained(..., quantization_config=bnb_config, device_map=device_index))
        peft_config = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            target_modules='all-linear',
            bias='none',
            inference_mode=False,
            r=8,
            lora_alpha=16,
            lora_dropout=0.
        )
        self.backbone = get_peft_model(self.backbone, peft_config)

        # simple classification head
        self.head = nn.Linear(self.config.hidden_size, 2, bias=False)

    def forward(self, encodings):
        out = self.backbone(**encodings).last_hidden_state  # (B, L, H)
        x = out[:, -1, :]  # use last token
        return self.head(x)  # (B, 2)
```

- `BitsAndBytesConfig(... "nf4" ...)`: 4-bit NF4 weights with double quantisation, so a 14B fits on one 16 GB T4 with room for activations. He said in the thread that GPTQ made "not much difference"; he chose bitsandbytes from habit.
- `device_map=device_index`: each peer lives wholly on one GPU. This matters below.
- `TaskType.FEATURE_EXTRACTION`, `target_modules='all-linear'`: LoRA on every linear layer of a headless backbone; r = 8 / alpha = 16 is his stated default for Qwen at 14B and below (for larger models he drops lr to 5e-5 or lower).
- `nn.Linear(hidden_size, 2, bias=False)`: instead of reading the Yes/No logits of the language-model head, he throws the lm_head away and trains a fresh 2-way classifier. That gives DML a clean two-class distribution to compare across peers with different vocabularies.
- `out[:, -1, :]`: with left padding, the last position is the final prompt token (`Answer:`), which has attended to the whole comment.

The loss, verbatim from the training cell of the same notebook:

```python
def kl_div_symmetric(logits_src, logits_t1, logits_t2, device_src):
    target = 0.5 * F.softmax(logits_t1.detach().to(device_src, non_blocking=True), dim=-1) + \
             0.5 * F.softmax(logits_t2.detach().to(device_src, non_blocking=True), dim=-1)
    return F.kl_div(
        F.log_softmax(logits_src, dim=-1),
        target,
        reduction='batchmean'
    )
...
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                # Forward passes
                logits_a = model_a(enc_a)
                logits_b = model_b(enc_b)
                logits_c = model_c(enc_c)
                
                # Supervised cross-entropy losses
                ce_a = F.cross_entropy(logits_a, labels_a)
                ce_b = F.cross_entropy(logits_b, labels_b)
                ce_c = F.cross_entropy(logits_c, labels_c)

                kl_a_bc = kl_div_symmetric(logits_a, logits_b, logits_c, device_a)
                kl_b_ac = kl_div_symmetric(logits_b, logits_a, logits_c, device_b)
                kl_c_ab = kl_div_symmetric(logits_c, logits_a, logits_b, device_c)

                # Total losses per model
                loss_a = ce_a + lambda_dml * kl_a_bc
                loss_b = ce_b + lambda_dml * kl_b_ac
                loss_c = ce_c + lambda_dml * kl_c_ab
```

- `target = 0.5 * softmax(t1) + 0.5 * softmax(t2)`: the target for one peer is the *average* of the other two peers' distributions. The DML paper's cohort version averages the two KL terms instead; averaging the targets first is a small, cheaper variant.
- `.detach()`: the target is a constant for this peer's update, so gradients never flow into the other peers through it. Each peer's optimiser only moves its own LoRA and head.
- `.to(device_src, non_blocking=True)`: peers sit on different GPUs (Qwen3-14B on `cuda:0`, Qwen3-8B and Qwen3Guard-Gen-4B both on `cuda:1`), so the 2-column logits are copied across. Only logits move, a few bytes per row, which is why this works without DDP.
- `enc_a`, `enc_b`, `enc_c`: each peer gets its own tokenisation of the same batch, since the tokenizers differ; the labels are the same rows.
- `loss_k = ce_k + lambda_dml * kl`: lambda = 1, no temperature, matching his finding that temperature did not help.

**One process, no DDP.** He wrote that "DML isn't parallelized since I couldn't get DDP to work with it ... made sure each model's full parameters fit on a single GPU." (A later comment says he used DDP, contradicting both the code and his earlier reply; the code is single-process.)

**Data.** The writeup says test positive and negative examples "along with their rules" were the training data. The code does a little more: it concatenates train.csv and test.csv, expands the four example columns of every row (positive = 1, negative = 0), and deduplicates on rule plus text. So the training set's own examples, covering the 2 train rules, are in as well; only the train `body` rows with their labels are unused. The prompt is Qwen's chat template with an empty `<think>` block and `Answer:`, no subreddit; the comment is unquoted in training and wrapped in quotes at inference.

**Inference and time budget.** No vLLM: a custom head is not a vocabulary logit, so vLLM's one-token readout does not apply. For each peer in turn, the same LoRA model is loaded on both GPUs and the test set is split into two halves balanced by length (10 length deciles, shuffled, halved), each half sorted by length, batch 16, two threads, output `softmax[:, 1]`. The writeup gives "about 5 hours" for joint training of the three peers and "around 5 hours" for inference; comments give 1 h 30 per epoch for the two-peer run and "9-10 hours for all 3 models". His local CV (stratified k-fold on rule and label, mean per-rule AUC over the 2 train rules) was dropped in favour of the leaderboard: "The LB turned out to be more reliable."

![Ensemble ladder: independent two-peer blend 0.929 / 0.925, DML two-peer blend 0.932 / 0.9271, DML three-peer blend 0.93237 / 0.92781, with the 0.002 seed-noise band marked](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-27.webp)

Follow the private bars: the step from independent to DML ensembling is about one seed-noise band, and the step from two to three peers is a third of a band. Most of DML's value already showed up in the single model in the table above.

**What did not work.** Noisy Student training ("didn't have much luck"), rewriting-based augmentation ("tiny and unstable boost"), and in his general experience MoRA and DoRA versus plain LoRA.

#### A post-deadline follow-up

After the deadline, yangjiahua [posted](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/614439) that adding his own augmentation to this recipe moved the score "from 0.92827 to 0.92894" (the post does not say public or private). His [notebook](https://www.kaggle.com/code/yangjiahua/jigsaw-dml-no-subreddit-dataaugment) (Apache 2.0) changes four things at once: it adds the labelled train `body` rows, adds rule-swap negatives, drops the empty `<think>` block from training prompts, and trains 3 epochs instead of 2. The augmentation, verbatim (Chinese comments translated in brackets):

```python
    # 3. 数据增强：生成不同规则的负例  [data augmentation: generate negatives under a different rule]
    sampled = dataframe.sample(frac=0.3, random_state=42).copy()
    all_rules = dataframe["rule"].unique().tolist()
    def get_different_rule(current_rule):
        choices = [r for r in all_rules if r != current_rule]
        return pd.Series(choices).sample(1).iloc[0]

    sampled["rule"] = sampled["rule"].apply(get_different_rule)
    sampled["rule_violation"] = 0

    # 合并增强数据  [merge augmented data]
    dataframe = pd.concat([dataframe, sampled], axis=0, ignore_index=True)
```

- `sample(frac=0.3, random_state=42)`: copy 30% of the training rows.
- `get_different_rule`: give each copy a randomly chosen *other* rule.
- `rule_violation = 0`: label the copy "does not violate". The bet is that a comment written to break "no advertising" usually does not break "no legal advice", which teaches the model to read the rule rather than just the comment's tone.
- `pd.concat`: append the swapped rows to the originals.

The label assumption is wrong whenever a comment breaks two rules at once, and the +0.0007 gain is inside seed noise with four changes bundled, so this is a suggestive idea, not an ablated one.

**Assessment:** DML is the most transferable idea in the top 8 that is not about the test examples. It turns "train two models and average" into "train two models that already agree where they should", and on this data it bought +0.004 private on the strongest single model, at the cost of fitting the whole cohort in memory at once (here, by quantising to 4 bits and pinning each peer to one GPU). Compared with 5th place's paradigm-diverse blend, it reaches a similar score with fewer, more similar models. The fragile parts are the ones he could not test in the time left: three peers versus two, and a 4B peer next to a 14B. For a real moderation team the lesson is cheap: if you already plan to ensemble two fine-tuned models, train them jointly with a KL term and you may not need the ensemble at serving time.

### 7th: ktr, start from a moderator

ktr (Kaggle kcotton21, GitHub ktrw1011, solo) finished 7th; the submission notebook is titled ["7th place private 0.92760"](https://www.kaggle.com/code/kcotton21/jigsaw-acrc-7th-place-private-0-92760) (Apache 2.0). Besides the [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/7th-place-solution) he published the [full source repo](https://github.com/ktrw1011/jigsaw-acrc-7th-place) under the MIT licence, which makes this one of the best-documented solutions in the top 10.

#### Data: drop the subreddit, vote away the conflicts

**What.** He ignored the `subreddit` column entirely, citing the [host's statement](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/591160#3254380) that annotators never used it: "not considering subreddit at all resulted in better scores (+0.007)". Then he unified labels. The same (rule, body) pair often appears with both labels, so each pair's label was replaced by its majority label, and pairs with a tied vote were dropped ("Keeping entries where majority voting was not possible (ties) slightly decreased the score"). Finally he deduplicated, which "significantly reduced training time".

**Why it worked here.** The +0.007 is the largest single number in his writeup, bigger than any backbone gap. A column the labellers never looked at can only teach the model spurious correlations, and with only 2 training rules, a model that keys on subreddit names learns nothing that transfers to 4 unseen rules. Majority voting attacks the label noise flagged in section 1 directly. No ablation table beyond these two sentences was published.

The code, verbatim from [`jigsaw/src/jigsaw/data.py`](https://github.com/ktrw1011/jigsaw-acrc-7th-place/blob/main/jigsaw/src/jigsaw/data.py) (MIT, Copyright (c) 2025 ktr; docstrings removed):

```python
def make_rule_body_hash_key(df: pd.DataFrame) -> pd.DataFrame:
    def func(x: pd.Series) -> str:
        content = f"{x['rule']}||{x['body']}"
        return hashlib.sha256(content.encode()).hexdigest()[:10]

    df["rule_body_hash_key"] = df.apply(func, axis=1)
    return df
def count_label(df: pd.DataFrame) -> pd.DataFrame:
    gp = df.groupby("rule_body_hash_key", as_index=False).agg(
        rule_violation_count=("rule_violation", lambda x: x.value_counts().to_dict()),
        rule_violation_unique=("rule_violation", lambda x: x.nunique()),
        rule_violation_common=("rule_violation", lambda x: x.mode()[0]),
        is_uniform=("rule_violation", lambda x: x.value_counts().nunique() == 1),  # noqa
    )
    df = df.merge(
        gp,
        on="rule_body_hash_key",
        how="left",
    )
    return df
def replace_common_label(df: pd.DataFrame) -> pd.DataFrame:
    # ラベルが同数ではないかつ、ラベルが0と1の両方が存在するもの
    cond = (~df["is_uniform"]) & (df["rule_violation_unique"] != 1)
    df.loc[cond, "rule_violation"] = df.loc[cond, "rule_violation_common"]
    return df
def drop_ambiguous_label(df: pd.DataFrame) -> pd.DataFrame:
    cond = (df["is_uniform"]) & (df["rule_violation_unique"]!=1)
    return df[~cond].reset_index(drop=True)
```

- `f"{x['rule']}||{x['body']}"` hashed to 10 hex characters: the key is rule plus comment text. Subreddit is deliberately absent, so the same comment under the same rule in two subreddits counts as one item.
- `rule_violation_unique`: how many distinct labels the key has (1 means consistent, 2 means conflict).
- `rule_violation_common = x.mode()[0]`: the majority label.
- `is_uniform`: true when every label value appears equally often. For a conflicting key (two labels) that means a tie, such as one 1 and one 0.
- `replace_common_label` (the Japanese comment reads "label counts are not equal, and both 0 and 1 are present"): a conflict with a clear majority gets the majority label.
- `drop_ambiguous_label`: a conflict with a tie is dropped. Note `is_uniform` is also true for a consistent key, which is why both functions also test `rule_violation_unique != 1`.

After this, rows are deduplicated on the key. The pool is the labelled train.csv `body` rows plus the test file's example columns (positive = 1, negative = 0). Unlike 6th place, train.csv's own example columns are not used; he noted that "all train `example` come from the body".

![Before and after: five rows sharing two rule-body keys, one key with labels 1, 1, 0 collapsing to a single row labelled 1, one key with labels 1, 0 dropped as a tie](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-28.webp)

The rows are illustrative; the rule is ktr's. Read left to right: count the labels per key, keep the majority, drop the tie, then keep one row per key.

**CV.** A 4-fold StratifiedKFold (seed 42) on the deduplicated train set, but "there was no correlation with LB at all", so CV only checked that models trained.

#### Backbones: safety-tuned models start closer

**What.** He swept the 8B to 14B models that fit a T4 under QLoRA and found "very few models that could exceed the 0.920 threshold". Verbatim from the [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/7th-place-solution):

| model | public | private |
| --- | --- | --- |
| Qwen3-14B | 0.926 | 0.919 |
| phi-4 | 0.924 | 0.920 |
| gemma-2-9b-it | 0.924 | 0.920 |
| shieldgemma-9b | **0.927** | **0.922** |
| Qwen3-8B-Guard | 0.923 | 0.921 |

![Backbone dot chart with safety-tuned ShieldGemma-9B and Qwen3-8B-Guard highlighted above Qwen3-14B on private](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-14.webp)

Compare the two columns of dots: on public the general Qwen3-14B is second, on private it drops to last, while the two safety-tuned models hold up.

**Why it worked here.** ShieldGemma-9B and Qwen3Guard-Gen-8B (his "Qwen3-8B-Guard", per the config's `base_model_name_or_path`) were pre-trained to judge text against a written policy, which is this task's exact shape. A LoRA on top starts from a model that already reads "rule + text, violation or not". He used them off the shelf ("I used an already trained one. I didn't train it myself"), and prompted each in its native template: ShieldGemma's policy-expert prompt and a Qwen3Guard-style `<BEGIN SAFETY POLICY>` prompt; the general models got a plain "# Task / # Rule / # Target Comment / # Output" prompt. The guard model "performed better than the vanilla model (0.920 -> 0.923)", a +0.003 the writeup does not label public or private.

**Reading the table.** The private spread across all five is 0.003 (0.919 to 0.922), about one and a half times seed noise, so no single backbone dominates. What stands out is the *public-to-private drop*: Qwen3-14B loses 0.007, the safety models lose 0.002 to 0.005. That pattern is suggestive of better generalisation to the private rules, but one run per model cannot separate it from noise. He also wrote that "adding gemma2-9b-it to the ensemble greatly boosted the score", with no number.

#### Training and inference config

From the [submission notebook](https://www.kaggle.com/code/kcotton21/jigsaw-acrc-7th-place-private-0-92760) and the repo's [`model.py`](https://github.com/ktrw1011/jigsaw-acrc-7th-place/blob/main/jigsaw-llm/src/jigsaw_llm/model.py):

| Setting | Value |
|---|---|
| Stack | Unsloth 2025.10.5, transformers 4.56.2, trl 0.23.0, peft 0.17.1, bitsandbytes 0.48.1; pre-quantised bnb-4bit checkpoints |
| LoRA | r = 16, alpha = 32, dropout 0, q/k/v/o/gate/up/down, Unsloth gradient checkpointing, max_seq_length 1024 |
| Trainer | SFTTrainer, completion-only loss on the "Yes"/"No" answer, batch 4, 1 epoch, paged_adamw_8bit, linear schedule, warmup 0.1, wd 0.01, grad norm 1.0, fp16, seed 42 |
| Learning rate | phi-4 1e-4, Qwen3-14B 2e-4, gemma-2-9b-it 1e-4, shieldgemma-9b 8e-5, Qwen3Guard-8B 2e-4 |
| Training schedule | two independent processes (`CUDA_VISIBLE_DEVICES=0` and `=1`): Qwen3-14B and phi-4, then gemma-2-9b-it and shieldgemma-9b, then Qwen3Guard-8B alone |
| Inference | vLLM 0.10.0 (V0), tensor parallel 2, fp16, max_model_len 768, enforce_eager, temperature 0, max_tokens 1, logprobs = 2 |
| Time | about 10 hours train plus inference for the four main models; per model end to end, phi-4 about 240 min, Gemma2 about 140 min (comment) |

Two independent processes is the simple answer to the problem 6th place solved with one process holding three models: without DML there is no reason for the models to see each other, so each GPU runs its own Unsloth job. He tried Qwen3-32B with QLoRA plus DDP and "couldn't implement it due to complexity". phi-4, Qwen3-14B and gemma-2 adapters were merged into their bases on CPU before vLLM; ShieldGemma and Qwen3Guard were served as base plus LoRA.

**The one-token readout**, verbatim from [`inference.py`](https://github.com/ktrw1011/jigsaw-acrc-7th-place/blob/main/jigsaw-llm/src/jigsaw_llm/inference.py) (MIT; lines 20-29 and 82-104, gaps marked):

```python
def to_logits(logprobs: list[Logprob]) -> np.ndarray:
    logit = np.zeros(2)
    for logprob in logprobs:
        if logprob.decoded_token == "No":  # noqa
            logit[0] = logprob.logprob
        elif logprob.decoded_token == "Yes":  # noqa
            logit[1] = logprob.logprob
        else:
            print("Unexpected token:", logprob.decoded_token)
    return logit
...
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=1, logprobs=2)

    batch_inputs = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            enable_thinking=False,
            add_generation_prompt=True,
        )
        for p in val_df["prompt"]
    ]
...
    fold_logits = []
    for output in vllm_outputs:
        _logprobs = list(output.outputs[0].logprobs[-1].values())  # pyright: ignore
        fold_logits.append(to_logits(_logprobs))
```

- `SamplingParams(max_tokens=1, logprobs=2)`: generate exactly one token and return the top 2 log-probabilities. After a completion-only fine-tune those two are almost always "Yes" and "No".
- `to_logits`: place the "No" log-prob in slot 0 and "Yes" in slot 1; anything else is printed as a warning and left at 0, a silent failure mode if the top 2 ever contains a third token.
- `enable_thinking=False`: suppresses Qwen3's thinking block so the first generated token is the answer.
- `logprobs[-1]`: the log-probs at the single generated position. The score used downstream is a function of these two numbers; because the blend ranks within each rule, any monotone transform gives the same result.

**Unlocking Gemma2 in fp16.** vLLM 0.10.0 refuses to run Gemma2 in float16 (T4s have no bf16), so he emptied the blocklist in place, verbatim from the notebook (cell 18):

```bash
# enable gemma float16 vllm infernece
sed -i '/^_FLOAT16_NOT_SUPPORTED_MODELS = {$/,/^}$/c\
_FLOAT16_NOT_SUPPORTED_MODELS = {}' /usr/local/lib/python3.11/dist-packages/vllm/config.py
```

- The address range `/^_FLOAT16_NOT_SUPPORTED_MODELS = {$/,/^}$/` selects the whole dictionary literal in vLLM's `config.py`, from its opening line to its closing brace.
- `c\` replaces that range with one line, an empty dictionary, so no model is barred from fp16.

A user in the thread hit vLLM's "The model type 'gemma2' does not support float16" error; ktr's fix was this edit plus `dtype="half"`, and his guess at why fp16 was safe here: "probably due to the special requirement of inferring only 1 token".

#### Ensemble: per-rule ranks, and a fifth model on two rules

Predictions were converted to ranks within each rule (`groupby("rule").rank()`) and averaged with fixed weights (notebook cell 53):

| Rules | phi-4 | Qwen3-14B | gemma-2-9b-it | shieldgemma-9b | Qwen3Guard-8B |
|---|---|---|---|---|---|
| Rules with Qwen3Guard | 0.2 | 0.4 | 0.10 | 0.2 | 0.10 |
| All other rules | 0.3 | 0.4 | 0.15 | 0.15 | not run |

Two things the table makes plain. First, the **fifth model, Qwen3Guard-8B, ran on only two rules**: the public "No Advertising" rule plus, in the private rerun, one rule that is not in the public pair ("The fifth model, Qwen3-8B-Guard, was only used to infer two rules"), presumably because the time budget ran out after four models. Second, the single best model, ShieldGemma, gets only 0.15 to 0.2, while **Qwen3-14B, the weakest private single, carries the most weight (0.4)**. The weights look tuned on the public leaderboard, where Qwen3-14B was second best; on private it was last. That is the clearest public-overfit risk in the solution, and the final 0.92760 private still beat every single model by 0.0056.

**What did not work.** Qwen3-32B trained on train data and inferring only the public rules was "significantly worse" than ensembles; synthetic data made the score worse (its training loss approached zero, a sign it was too easy).

**Assessment:** ktr's solution is the cleanest demonstration that *backbone choice is a data decision*: a model pre-trained on policy judgement is, in effect, pre-trained on more data of this task. The measurable gain is modest, ShieldGemma at 0.922 private against 0.919 to 0.920 for general models of similar size, but it costs nothing beyond knowing the model exists. The bigger, cheaper wins were the data steps (+0.007 from dropping subreddit, a reported gain from majority voting), which recur in other top writeups. Compared with 6th place, he got a similar private score (0.92760 against 0.92781) with no distillation at all, only diversity across vendors and pre-training. The fragile parts are the public-tuned blend weights and a fifth model that touched only two rules. For real moderation work this is the most directly transferable writeup: start from a guard model, prompt it in its native policy format, clean conflicting labels by vote, and keep the metadata the labellers never saw out of the model.

### 8th: Reddit comment moderators, seeds and buckets

muyouqian4, williamwu88 and justforfun44 (team "Reddit comment moderators") posted a bilingual English and Chinese writeup titled "[8th] Qwen3-14B*3 + Llama2-13B*1 + bge-base-en-v1.5" ([topic 613195](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613195)). Its three comments are congratulations only, so there is no Q&A to mine. The useful extra material is code: the team's full train-and-infer pipeline ([muyouqian4/ex-qwen3-2-llama2-llama3-da-qwen3-llama3](https://www.kaggle.com/code/muyouqian4/ex-qwen3-2-llama2-llama3-da-qwen3-llama3), last run 2025-12-30, after the deadline) and two ensemble notebooks that match their final submissions ([williamwu88/giga-ensemble-top-932](https://www.kaggle.com/code/williamwu88/giga-ensemble-top-932) and [justforfun44/mega-ensemble-with-930](https://www.kaggle.com/code/justforfun44/mega-ensemble-with-930)). Their story is the most honest engineering account in the top 10: they never built a cross-validation, they trained the biggest models of any team on two T4s, and almost every trick they describe is about time, not accuracy.

**The final submissions.** The writeup lists both picks as slot tables ([topic 613195](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613195)). The "seed" column holds slot labels; in the code the actual `SEED` values are 3042 to 3047.

LB 0.933, PB 0.927:

| slot | model |
|---|---|
| 42 | qwen3-14b |
| 43 | qwen3-14b |
| 44 | qwen3-14b |
| 45 | llama2-13b |
| 46 | bge-base-en-v1.5 |

LB 0.932, PB 0.926:

| slot | model |
|---|---|
| 42 | qwen3-14b |
| 43 | qwen3-14b |
| 44 | qwen3-14b |
| 45 | llama2-13b |
| 46 | llama3.1-8b |
| 47 | llama3.1-8b |

The two picks differ by 0.001 on both leaderboards, which is inside the roughly 0.002 seed noise of this competition. Swapping a cheap embedding retriever for two 8B LoRAs bought nothing measurable. The common core, three Qwen3-14B plus one Llama2-13B, is what scored.

![Stacked weight bar for the 0.933 / 0.927 submission: Qwen3-14B slots 42, 43, 44 and Llama2-13B at 0.2125 each, the triplet FAISS retriever at 0.15, all on global ranks](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-29.webp)

The bar redraws the blend line from the team's ensemble notebook: `0.85*(0.25*q42 + 0.25*q43 + 0.25*q44 + 0.25*q45) + 0.15*faiss` on global ranks, so each LLM carries 0.2125 and the retriever 0.15. Look at how much weight a tiny embedding model gets next to 14B LoRAs; it is there for diversity, not for its own score.

**Per-slot configuration.** From the trainer scripts in [muyouqian4/ex-qwen3-2-llama2-llama3-da-qwen3-llama3](https://www.kaggle.com/code/muyouqian4/ex-qwen3-2-llama2-llama3-da-qwen3-llama3):

| slot | base model | extra data | lr | launch |
|---|---|---|---|---|
| 42 | Qwen3-14B, Unsloth bnb-4bit | yes | 2e-4 | single GPU 0 (subprocess) |
| 43 | Qwen3-14B | yes | 2e-4 | single GPU 1 |
| 44 | Qwen3-14B | no (concat commented out) | 2e-4 | single GPU 0 |
| 45 | Llama-2-13B, bnb-4bit | yes | 2e-4 | single GPU 1 |
| 46 | Meta-Llama-3.1-8B, bnb-4bit | yes | 4e-4 | `accelerate launch --multi_gpu --num_processes=2` |
| 47 | Meta-Llama-3.1-8B, bnb-4bit | same template | 4e-4 | accelerate, 2 GPUs |

Common to all: max length 256, LoRA r=16, alpha=16, dropout 0.05 on all seven projections (q, k, v, o, gate, up, down), 2 epochs, per-device batch 16, no gradient accumulation, paged_adamw_8bit, weight decay 0.01, cosine schedule with 5% warmup, fp16, `torch_compile`, `group_by_length=True`, deterministic cuDNN. One detail worth stealing: the `lm_head` is replaced by a frozen one-output dummy Linear, since the classifier never needs the vocabulary projection, which frees a large slab of T4 memory. Commented timing notes beside the model paths read qwen3-8b "7:45", llama-3-8b "7:45", gemma-2-9b "12:41", llama-2-13b "17", Qwen3-14B "15" (units unstated), and Qwen2.5-14B "cannot run yet", because it loaded onto GPU 0 and then ran out of memory moving to GPU 1. Note that slot 44 trains without the extra data, so the three "Qwen3-14B seeds" are really two seeds of one data mix and one of another; that is a sensible hedge, but it is not pure seed averaging.

**Technique 1: a classifier head instead of a Yes/No token.**
- **What.** They dropped Unsloth's SFT-style classification notebook ([unsloth_classification.ipynb](https://colab.research.google.com/github/timothelaborie/text_classification_scripts/blob/main/unsloth_classification.ipynb)) for a conventional `AutoModelForSequenceClassification`-style readout: the hidden state of the last non-pad token goes into `Linear(hidden, 2, bias=False)`, trained with cross-entropy; inference is `softmax[:, 1]`. The prompt is "You are a Reddit comment moderator. Based on the rule, does the comment post a violation?" followed by the rule and the comment, which is where the team name came from. No subreddit and no few-shot examples in the prompt.
- **Why it worked here.** Per-rule AUC only needs a well-ordered score, and a 2-way head trained directly on cross-entropy produces exactly that with a 256-token input. Short inputs are what made 14B models trainable in 12 hours on T4s.
- **Assessment.** The team says plainly they chose it "simply because it's more conventional. We are not sure which one is better." No ablation exists. The 1st-place solution kept the generative Yes/No token; 8th dropped it and still landed about 0.002 private behind 1st, which suggests the readout is a second-order choice once the model is 14B and test-time trained. For a production moderation team the head is the easier artifact to serve: one forward pass, no tokenizer-dependent answer tokens.

**Technique 2: data cleaning and "absolute negatives".**
- **What.** Majority label per (body, rule), then deduplication. Extra rows come from a pre-built labelled CSV (`1003-extra-data03/extra_translated_output.csv`, [dataset](https://www.kaggle.com/datasets/muyouqian4/1003-extra-data03)), whose rules are mapped to competition rules by matching their first five lowercase characters. The writeup describes adding "absolute negative samples" from the official unlabelled dataset and trying guessed positives from the same corpus, reverted if the leaderboard dropped. How the negatives were selected is not in the code (it was done offline) and not published.
- **Why it worked here.** The labels were noisy, with the same pair appearing under both labels; voting removes contradictions that would otherwise teach the head nothing. Extra negatives target the failure Nikita Babych described in the forum (below): many true negatives look exactly like violations.
- **Assessment.** No delta is published for either step, so their share of the 0.927 is unknown. The majority vote is free and almost every top team did some version of it. The guessed-positive loop is leaderboard-driven and the most fragile thing in the pipeline.

**Technique 3: leaderboard-only validation, averaged over seeds.**
- **What.** "No CV, code was only adjusted based on the LB. Each submission was an ensemble of the same model and parameters with 4 different seeds, ensuring stable improvement rather than noise." Their argument: the split is random and the public part is 29% of about 55k rows, so mean AUC on it is stable.
- **Why it worked here.** A random split of roughly 16,000 public rows across six rules is large enough that a seed-averaged change of a few thousandths is real. Averaging four seeds per experiment cuts the seed noise by about half.
- **Assessment.** It worked: public-to-private drop was 0.006, the same as 9th place. But the writeup publishes no seed standard deviation, so "stable" is asserted, not measured. They also tried "simulating CV during training" and it did not help. Compare 9th place, who deliberately chose a data construction that was less tuned to the leaderboard and regretted it after private was revealed.

**Technique 4: getting 14B models through two T4s.**
- **What.** Training: Qwen3-14B could only train one model per GPU, two in parallel, not the 2-GPU data-parallel mode the 8B used; the team's guess is that the model must first load onto GPU 0. Llama2-13B and smaller trained in parallel. Unsloth had to be initialised before training. `group_by_length=True` doubled training speed. Inference: deduplicate (body, rule), tokenize to 256, sort by length, greedily split the rows into two chunks with equal token sums, run one process per GPU (5 s apart), and within each GPU use three length buckets: below 64 tokens at batch 64, 64 to 127 at batch 32, 128 and above at batch 16. The writeup credits the 4x inference speedup to the combination "evenly distribute data to the two GPUs, sort the data from shortest to longest, and perform parallel inference", not to sorting alone; the buckets then freed enough time "to add one more 8B model".

![Illustrative comments sorted by length into three buckets across two GPUs, the saved time spent on one more 8B model](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-15.webp)

The length-balanced split from the predictor script ([muyouqian4/ex-qwen3-2-llama2-llama3-da-qwen3-llama3](https://www.kaggle.com/code/muyouqian4/ex-qwen3-2-llama2-llama3-da-qwen3-llama3), cell 15, `predicter_script.py`, Apache 2.0):

```python
    tokenized_test_dataset = tokenized_test_dataset.map(add_length, batched=True, batch_size=1000)
    tokenized_test_dataset = tokenized_test_dataset.sort('length')
    
    tokenized_df = tokenized_test_dataset.to_pandas()

    num_gpus = 2
    def balanced_split(df, num_splits=2):
        total_length = df['length'].sum()
        target_per_split = total_length / num_splits
        chunks = [[] for _ in range(num_splits)]
        current_sums = [0] * num_splits
        for _, row in df.iterrows():
            min_idx = current_sums.index(min(current_sums))
            chunks[min_idx].append(row)
            current_sums[min_idx] += row['length']
        return [pd.DataFrame(chunk) for chunk in chunks]
```

- `map(add_length)` then `sort('length')`: every row gets its token count, and the whole test set is ordered short to long, so neighbouring rows pad to nearly the same length.
- `balanced_split`: balances by **token count**, not row count, because attention cost scales with tokens. A row-count split would give one GPU the long tail and leave the other idle.
- `current_sums.index(min(current_sums))`: greedy assignment; each row goes to whichever GPU currently has fewer tokens. Since rows arrive sorted, both chunks stay sorted, and each ends up with a similar length profile.
- `target_per_split` is computed and never used: a leftover, harmless.
- Each chunk is then cut into the three buckets (`len_b1 = 64`, `len_b2 = 128`) and run at batch 64, 32 and 16, so short comments fill the GPU while long ones do not overflow it.

- **Why it worked here.** Reddit comments are mostly short with a long tail. Padding a batch to its longest member wastes most of the compute on short rows; sorting plus buckets removes that waste, and token balancing removes the second GPU's idle time.
- **Assessment.** This is the most transferable thing in the writeup. It does not change a single prediction, yet it is what let three 14B models and a 13B fit the 12-hour budget, and this post's reading of the top-8 versus 9 to 20 gap (bigger models in the same box) says that is where the ranks were decided. In a real moderation queue the same sort-and-bucket batching is the standard throughput trick for variable-length text.

**Technique 5: rank blending, plus a retriever for diversity.**
- **What.** "Ensembling based on global ranking was better than ensembling based on within-rule ranking." No numbers are published. In the 0.933 blend notebook each model's scores become global ranks `rank/(n+1)`, then four LLMs average at 0.25 each, mixed 0.85 to 0.15 with the "bge" part. That part is not a fine-tuned classifier: it is a triplet-loss sentence-transformer (margin 0.25, lr 2e-5, 1 epoch, on a 35% subsample of test triplets) scored by FAISS distance, adapted from the public [triplet and FAISS speed-run notebook](https://www.kaggle.com/code/nghiahoangtrung/jigsaw-speed-run-10-min-triplet-and-faiss). In the public notebook its backbone is Qwen3-Embedding-0.6B, with bge-small, bge-base, bge-large and embeddinggemma commented as alternatives. The earlier [mega-ensemble-with-930](https://www.kaggle.com/code/justforfun44/mega-ensemble-with-930) blended 0.9 LLM with 0.1 of a public DeBERTa-v3-base.
- **Why it worked here.** The metric is AUC averaged per rule, so within a rule only order matters. Global ranks still put every model on the same uniform scale before averaging, which is what matters for the blend.
- **Assessment.** The global-versus-within-rule claim is surprising, because the winner and several other top teams normalised per rule. With no published numbers, and with the team's own December notebook using within-rule ranking (`groupby('rule').rank(pct=True)`, weights 0.25 x4 plus 0.1 x2 for the Llama3.1-8Bs) as its active cell, treat it as "no measurable difference for them", not as a rule.

**What did not work:** pseudo-labelling, and simulating CV during training. No numbers given.

**Assessment:** 8th place is the brute-force entry done well: the biggest backbones that would fit, a simple classifier head, short inputs, and an inference scheduler that turned saved minutes into another model. Most of the score comes from three Qwen3-14B LoRAs plus Llama2-13B; the embedding retriever and the 8B variants are within noise of each other. The weak spots are documentation, not engineering: no CV, no seed standard deviation, no numbers for the data steps or the ranking choice. Copy the batching code; treat the other claims as untested hypotheses.

### 9th: lllleeeo + mango, bringing it all together

lllleeeo and mango (mango789) titled their writeup "9th Place Solution: Bringing It All Together" ([topic 613185](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613185)), and the title is exact: three families of models, each built from a public notebook, then rank-blended. The full pipeline is public as [mango789/jigsaw-ensemble-all](https://www.kaggle.com/code/mango789/jigsaw-ensemble-all) (last run 2025-10-20, T4), which matches the composition of their first submission. lllleeeo has no public kernels. It is the best-documented case in this competition of small models (3B to 7B) reaching gold by spending the 12 hours on breadth.

**Part 1: generative test-time training.** The starting point was wasupandceacar's public [Llama-3.2-3B pseudo-training notebook](https://www.kaggle.com/code/wasupandceacar/jigsaw-pseudo-training-llama-3-2-3b-instruct), itself built on the [test-time training notebook](https://www.kaggle.com/code/barnobarno/test-time-training-tt). That baseline already trained on 5% of the hidden test rows (`frac = 0.05`) together with train.csv (`use_train = True`), put `Subreddit: r/{subreddit}` in the prompt, used LoRA r=64, alpha=128, and ran under DeepSpeed in bf16. The milestone log, public LB only ([topic 613185](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613185)):

| step | change | runtime | public LB |
|---|---|---|---|
| 0 | wasupandceacar's Llama-3.2-3B notebook | | 0.916 |
| 1 | Qwen3-4B-Instruct-2507, "using only 5% of the test data" (train.csv dropped) | | 0.919 |
| 2 | Unsloth TTT | 7.5 h on 2 GPUs to 2.5 h on 1 | 0.920 |
| 3 | remove subreddit ("pure noise when training with examples in testset") | 2.5 h to 2.1 h | 0.922 |

![Step chart of Part 1: public LB 0.916, 0.919, 0.920, 0.922 across four milestones with runtimes 7.5 h, 2.5 h, 2.1 h, then three self-ensembles at 0.924, 0.923, 0.918 public merging into 0.930 public and 0.924 private](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-30.webp)

Read the chart left to right: each step adds 0.001 to 0.003, all of them near the noise floor on their own, and the runtime falls from 7.5 to 2.1 hours. The real jump comes at the right edge, where three cheaper models are ensembled; that is what the saved hours bought.

The "only 5%" in step 1 is easy to misread. The baseline already used 5% of test; the team's change was `use_train = False`, training on test examples alone.

**Configuration** (from [mango789/jigsaw-ensemble-all](https://www.kaggle.com/code/mango789/jigsaw-ensemble-all)): the prompt is a system line, "You are given a comment from reddit and a rule. Your task is to classify whether the comment violates the rule. Only respond Yes/No.", then the rule, one positive and one negative example, and "Now classify: Comment: ... Violation:"; no subreddit. Each of a test row's four example columns becomes a training body, shown with the other same-class example and a random opposite-class example as shots. Loss is masked to the final Yes/No token. Unsloth 4-bit, max sequence 2048, LoRA r=64, alpha=128, dropout 0.1 on all seven projections, batch 8 with gradient accumulation 4, adamw_8bit, lr 1e-4, weight decay 0.01, cosine, 3% warmup, 1 epoch. Inference runs in vLLM (fp16, max model length 2048, prefix caching, LoRA rank 64) with a `MultipleChoiceLogitsProcessor` restricted to Yes/No, `max_tokens=1`, score = P(Yes), test split in half across the two GPUs. Per model: Qwen3-4B seed 42, frac 0.05; Llama-3.2-3B seed 789, frac 0.06; Qwen2.5-7B-Instruct seed 3407, frac 0.05; Phi-3.5-mini seed 1016, frac 0.06. Qwen3-4B and Llama-3B train in parallel, one per GPU.

**Data volume and the stable choice.** The team found generative models "extremely sensitive to data volume, likely due to repeated examples and noisy data". Rather than tune the fraction to the public LB, they used a more stable construction: all deduplicated examples, each matched at random with a positive and a negative example. Ensembled with the original models ([topic 613185](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613185)):

| Model | Runtime (hours) | LB | PB |
|---|---|---|---|
| Qwen3-4B-Instruct-2507 | 3.0 | 0.924 | 0.918 |
| Llama 3.2 3B | 2.5 | 0.923 | 0.916 |
| Phi-3.5-Mini-Instruct | 3.5 | 0.918 | 0.913 |

"Ensembling these three ensemble models achieved LB 0.930 (PB 0.924) with a runtime of 9 hours." So Part 1's 0.924 private is an ensemble of three self-ensembles, 0.006 above its best member. Phi-3.5 is 0.005 behind on private yet still worth including: diversity again. The stable construction "turned out to be suboptimal after the private LB was revealed", an unusual and useful admission: refusing to overfit the public board cost them, the opposite of 8th's leaderboard-only experience.

- **Assessment of Part 1.** The steps are individually small, and the biggest single lever, removing the subreddit, matches the winner's call and Nikita Babych's forum observation. Unsloth's contribution is time, not accuracy (+0.001), and time is the currency here. The ceiling is the backbone size: 8th trained 14B models on the same hardware, and their LLM-heavy blend reached 0.927 private, 0.003 above 9th's whole Part 1.

**Part 2: encoder classifiers.** Built on the Team U DONNO WHO and DLH notebooks ([DeBERTa-v3-base 3 epochs](https://www.kaggle.com/code/nahidhossainredom/deberta-v3-base-3-epochs-lb-0-906), [DeBERTa-small 2 epochs](https://www.kaggle.com/code/daylighth/acrc-deberta-small-2epochs-1hr)), with three changes: twice the learning rate on the classification head, mean pooling instead of CLS, and layer-wise learning-rate decay. Results ([topic 613185](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613185)):

| Model | Runtime (hours) | LB | PB |
|---|---|---|---|
| DeBERTa-v3-base | 0.5 | 0.909 | 0.902 |
| E5-base | 0.5 | 0.910 | 0.904 |
| MPNet-base | 0.5 | 0.906 | 0.900 |

Ensemble: LB 0.921, PB 0.913, in 1.5 hours. Asked in the comments what the changes bought, lllleeeo answered: "The improvement is around 0.003 compared to the previous classification models. We mainly validated it on one model (DeBERTa) first, and once it proved effective, we applied it to the other models directly." Configs from the notebook: DeBERTa 3 epochs, backbone LR 4e-5 and head 8e-5, max length 512, batch 8; E5 3 epochs, 8e-5 and 16e-5, batch 16; MPNet 4 epochs, 8e-5 and 16e-5, batch 16; AdamW, weight decay 0.01. There is also a small feature that turns URLs into keywords (`url_to_semantics`).

The layer-wise decay grouping, from [mango789/jigsaw-ensemble-all](https://www.kaggle.com/code/mango789/jigsaw-ensemble-all), cell 2 (Apache 2.0; "..." marks an elided dictionary and print block):

```python
    lr_decay_middle = 2.6
    lr_decay_front = 2.6 * 2.6  # 6.76
    ...
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        if 'classifier' in name:
            param_groups['classifier'].append(param)
        elif 'deberta' in name:
            if 'embeddings' in name:
                param_groups['embeddings'].append(param)
            elif 'encoder.layer' in name:
                layer_num = int(name.split('encoder.layer.')[1].split('.')[0])
                if layer_num <= 3:
                    param_groups['front_layers'].append(param)
                elif layer_num <= 7:
                    param_groups['middle_layers'].append(param)
                else:
                    param_groups['back_layers'].append(param)
            else:
                param_groups['back_layers'].append(param)
```

- `lr_decay_middle = 2.6`, `lr_decay_front = 2.6 * 2.6`: two divisors. Layers 4 to 7 train at base/2.6, layers 0 to 3 and the embeddings at base/6.76; layers 8 to 11 at the base rate.
- `'classifier' in name`: the head gets its own group, which the optimizer setup runs at twice the base rate (8e-5 for DeBERTa's 4e-5).
- `name.split('encoder.layer.')[1].split('.')[0]`: parses the layer index out of the parameter name, so the grouping works on any 12-layer DeBERTa without hand-listing modules.
- The final `else`: any other `deberta` parameter that is neither embedding nor numbered layer falls into the back group at full rate.

- **Why it worked here.** With about four labelled examples per test row, the encoder sees little data per rule. Lower rates on early layers keep general language features intact, while the fresh head learns quickly. Mean pooling uses every token of a short comment instead of one summary vector.
- **Assessment of Part 2.** The +0.003 is a single-model measurement on DeBERTa, just above the 0.002 noise, and it was not re-measured on E5 or MPNet. At 0.5 hours a model, Part 2 costs a sixth of Part 1 and scores 0.011 lower private; its value is diversity in the blend, not standalone strength. Teams with 14B LLMs (8th's DeBERTa in their 0.930 notebook at 0.1 weight) reached the same conclusion: encoders earn a small slot, never the lead.

**Part 3: triplet retrieval.** Based on the Aurora Rabbit and Ertuğrul Demir triplet notebooks (the public speed-run notebooks [nghiahoangtrung/jigsaw-speed-run-10-min-triplet-and-faiss](https://www.kaggle.com/code/nghiahoangtrung/jigsaw-speed-run-10-min-triplet-and-faiss) and [datafan07/jigsaw-speed-run-10-min-triplet-and-faiss](https://www.kaggle.com/code/datafan07/jigsaw-speed-run-10-min-triplet-and-faiss)). A bge-base-en-v1.5 sentence-transformer (mean pooling, max sequence 256) is fine-tuned with triplet loss (margin 0.25, lr 2e-5, 1 epoch, batch 32, augmentation factor 2) on all test triplets with the rule as anchor. At inference, per rule, positive and negative example embeddings are reduced with UMAP to 32 dimensions and clustered (agglomerative, up to 3 clusters); a comment scores the distance to the nearest violating centroid minus the distance to the nearest compliant one. The team ensembled a single-centroid version and the UMAP-clustered version: LB 0.909, PB 0.904, 1.5 hours. The public notebook shows only the clustered variant.

- **Assessment of Part 3.** It is the weakest part and gets the smallest weight, as it should. Multiple centroids per class is a sensible idea for rules like "no advertising" whose violations come in several distinct styles, but no single-versus-clustered number is published.

**The blend and the two submissions.** The writeup: ensemble within each part, rank-normalise within each part, then 0.7 x Part 1 + 0.25 x Part 2 + 0.05 x Part 3, "based on LB performance".

![Three parts at 0.924, 0.913 and 0.904 private, widths 0.7, 0.25 and 0.05, and the final at 0.927 private](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-16.webp)

The public notebook does something slightly different. Cell 47 of [mango789/jigsaw-ensemble-all](https://www.kaggle.com/code/mango789/jigsaw-ensemble-all) (Apache 2.0):

```python
rq = q['rule_violation'].rank(method='average') / (len(q) + 1)
rl = l['rule_violation'].rank(method='average') / (len(l) + 1)
rp = p['rule_violation'].rank(method='average') / (len(p) + 1)
rq7b = q7b['rule_violation'].rank(method='average') / (len(q7b) + 1)

rd = d['rule_violation'].rank(method='average') / (len(d) + 1)
re = e['rule_violation'].rank(method='average') / (len(e) + 1)
rm = m['rule_violation'].rank(method='average') / (len(m) + 1)

rf = f['rule_violation'].rank(method='average') / (len(f) + 1)


blend = (2 * rq + 2 * rl + 2 * rp + 2 * rq7b) + (rd + re + rm + rf)
```

- Lines 1 to 4: the four generative models (Qwen3-4B, Llama-3.2-3B, Phi-3.5-mini, Qwen2.5-7B), each turned into a global rank in (0, 1) with `rank/(n+1)`; ties get the average rank.
- Lines 6 to 8: the three encoders (DeBERTa, E5, MPNet), same transform.
- Line 10: the triplet retriever.
- `blend`: weight 2 for each generative model and 1 for everything else, so the effective shares are 8/12 = 0.667 generative, 3/12 = 0.25 encoder and 1/12 = 0.083 retriever. There is no separate within-part normalisation step, and the ranks are global, not per rule.

The two schemes are close (0.667 versus 0.7, 0.083 versus 0.05) and either is far below the threshold where the private score would visibly move, so the figure's 0.7 / 0.25 / 0.05 stands as the writeup's version. The two final submissions ([topic 613185](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613185)):

| Submission | Part 1 composition | runtime | LB | PB |
|---|---|---|---|---|
| 1 | four models trained in parallel on 2x T4 with different seeds: Qwen3-4B-Instruct-2507, Llama 3.2 3B, Phi-3.5-Mini-Instruct, Qwen2.5-7B-Instruct; plus Parts 2 and 3 | 9 h | 0.933 | 0.927 |
| 2 | Qwen3-4B, Llama 3.2 3B, Phi-3.5-Mini, each on two training-data configs, self-ensembled (6 models); plus Parts 2 and 3 | 11 h | 0.933 | 0.926 |

Two more hours and two more models bought nothing (0.001 private the wrong way, inside noise). The extra Qwen2.5-7B, a bigger backbone, was worth about as much as two more data configs of the small ones.

**What did not work** (no numbers published): two-stage training, semantic matching to pick positive and negative examples, a rule-specific prompt, label smoothing, logit-based ensembling, layer freezing, SENet fusion of CLS, mean and max pooling, and rule-based ensemble weighting.

**Assessment:** 9th place shows how far public notebooks plus discipline can go. Nothing in the pipeline is original, and the writeup says so with full credits; the contribution is careful assembly and an honest log. Part 1 carries the score (0.924 private alone, 0.003 short of the final), Part 2 adds about 0.003 by diversity, Part 3 is close to decoration. The cost of staying with 3B to 7B models shows at the top: 8th used the same 2x T4 for 14B models and tied 9th exactly on both boards (0.933 / 0.927). For a real moderation team, 9th's recipe is the cheaper one to run: small LoRAs refreshed per rule plus a half-hour encoder, and it gives up almost nothing.

### 10th: Nikita Babych, no writeup

Nikita Babych (Kaggle `nikitababich`), who finished 10th solo, published no solution. What was searched, as of 2026-12-10: all 233 topics of the competition forum (sorted by top, new and hot), which hold solution posts for 1st to 9th, 11th to 13th and several lower ranks but nothing for 10th; his public Kaggle notebooks (six, for BirdCLEF 2025 and 2026, ISIC and Santa 2023, none for Jigsaw); two candidate GitHub accounts and a repository search for the competition name; his LinkedIn profile and a clist account (both blocked automated fetches); the 1st-place comment thread; and five web searches. The method stays "?". He is a strong solo competitor, with public 1st-place BirdCLEF inference notebooks under his account, so the missing writeup says nothing about the solution's quality.

His only public Jigsaw text is a pre-deadline forum thread, ["Let's discuss the goal of the competition"](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/596670) (2025-08-04). It is opinion, not method, but it anticipated two things the winners later confirmed:

- The provided examples "look more like generic examples of common rule violations, with no real connection to a specific subreddit", and "I didn't notice that the subreddit name had much effect on classification results with few exceptions". The task, he argued, was general rule-violation classification rather than a subreddit-specific one. 1st and 9th place both dropped the subreddit.
- "Even large LLMs show rocauc around 0.5 without fine-tuning or few-shots, likely because there are many true negatives that look exactly like ones that should violate the given rules." That is the case for test-time training on the shipped examples, which every top team adopted, and for the hard-negative data 8th place added.

A later reply asked him to share insights from his past submissions; the thread holds no answer.

## 8. Ranks 11 and below, grouped by approach

### Smaller LLMs plus encoders (11th, 15th)

#### 11th place: takaito / Muj!rush! / yukko08 / S4nkurero, the only gold team capped at 4B

Sources: the writeup [11th Place Solution](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/11th-place-solution), takaito's Japanese retrospective [Jigsaw - Agile Community Rules Classificationのまとめ](https://takaito0423.hatenablog.com/entry/2025/12/29/000232), and his meetup talks ([Osaka 2025#3](https://speakerdeck.com/takaito/guan-xi-kagglerhui-jiao-liu-hui-in-osaka-2025-number-3), [Kanto #5](https://speakerdeck.com/takaito/di-5hui-guan-dong-kagglerhui-2025nian-nikai-cui-saretakagglekonpenozhen-rifan-ri)). No code is public: no GitHub repo by any team member turned up, and no ablation table beyond the numbers below was published. The team was a merger of takaito with the Muj!rush! / yukko08 / S4nkurero team; "Miyaki" is the real-life name takaito uses in his talk for the teammate who sped up LLM training.

Everything was trained on the test file's own examples (online training), and the diversity came from three model families plus two prompt styles. The solution diagram lists **9 online predictions**, then **4 pseudo-label models**, combined in a **weighted ensemble of 13 predictions**.

![The 11th-place example-combination TTA: one test row's two positives and two negatives form a 2 by 2 grid of four prompts, each scored once, the four P(Yes) averaged; below it, the hard pseudo-label stage moving private AUC from 0.92579 to 0.92734](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-32.webp)

The grid is the whole TTA idea: training on few-shot prompts is expensive, but scoring the same row four times with a different positive and negative pair is cheap. The bottom strip is the one before/after the team published.

**Encoders (takaito).** *What:* gte-multilingual-base, two seeds trained in parallel, one per T4, with the layers near the input frozen to cut time. Alone it scored public **0.914 in 9 minutes** (a late submission with more training: 0.915 in 12 minutes), and takaito's online BERT ensemble had reached public **0.926** before the merge. A public [deberta-v3-base notebook](https://www.kaggle.com/code/nahidhossainredom/deberta-v3-base-3-epochs-lb-0-906) (0.906 by its title) stayed in because the other half of the team used it. *Why it worked here:* bodies are short Reddit comments, so base-size encoders converge in minutes and leave the 12-hour budget for LLMs; locally, base beat large, and multilingual beat English-only. *Assessment:* an encoder ensemble at 0.926 public on its own is a strong result for under an hour of GPU, close to 12th place's distilled DeBERTa (below).

**Per-rule SentenceBERT (Muj!rush!).** *What:* one embedding model per rule, trained on that rule's test examples only: the rule text is the anchor, the two positive examples are pulled towards it and the two negatives pushed away, with SentenceTransformers `CosineSimilarityLoss`. The score is cosine(rule embedding, body embedding). bge-large-en-v1.5 was tuned to the public LB and gte-large-en-v1.5 to local CV, with hyperparameters per rule; all six rules train and infer in about **35 minutes**. (takaito's blog calls it triplet-style distance learning; the writeup names CosineSimilarityLoss, and is the more specific source.) *Why:* it adds a geometrically different view of "closeness to the rule" that is uncorrelated with a Yes/No logit. *Assessment:* diversity at low cost; no standalone score was published, so its weight in the final is unknown.

**LLMs with example-combination TTA (S4nkurero, takaito).** *What:* built on the public [Llama-3.2-3B pseudo-training notebook](https://www.kaggle.com/code/wasupandceacar/jigsaw-pseudo-training-llama-3-2-3b-instruct) (LB 0.916 per the writeup). They tried Llama-3.2-3B, Qwen3-4B-Instruct-2507, Llama-3.2-1B and Gemma-2B-IT, and kept Llama-3.2-3B and Qwen3-4B-Instruct-2507. The training loop was reworked to run much faster than the public one (a commenter put the public one at about 6 hours). At inference, instead of one random positive/negative pair, every combination is scored: 2 positives times 2 negatives, **4 passes**, averaged. A **zero-shot** variant (no examples in the prompt) was trained too. *Why:* the prompt's example pair is a source of variance; averaging over the four pairs removes it at inference cost only. *Assessment:* sensible, but unquantified: no with/without TTA number exists.

**Hard pseudo-labels (takaito).** *What:* ensemble the current predictions on test bodies, mark the top and bottom share per rule as 1 and 0 (the exact percentage is not published), then continue training two gte-multilingual-base models and the two **zero-shot** LLMs from their stage-1 LoRA adapters. Zero-shot prompts were used because few-shot pseudo-labelling made prompts long and forced them to cut data. *Why:* the given examples are heavily duplicated across rows, so the test bodies add comment diversity the examples lack. In a post-deadline check it moved private from **0.92579 to 0.92734**, and takaito writes that without it they would have fallen out of the gold zone.

| Component (11th) | Published number | Source |
|---|---|---|
| gte-multilingual-base, online | public 0.914 (9 min); 0.915 (12 min, late sub) | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/11th-place-solution) |
| takaito's online BERT ensemble, pre-merge | public 0.926 | writeup |
| public deberta-v3-base notebook | 0.906 (title) | writeup |
| public Llama-3.2-3B TTT base code | 0.916 | writeup |
| Final ensemble, without / with hard pseudo-labels | private 0.92579 / 0.92734 | writeup |

The pseudo-label step is worth 0.00155 private AUC, a little under the 0.002 seed noise seen elsewhere in this competition, yet it is the difference between gold and silver at this density.

**What failed.** Models above 4B (Llama-3-8B, Gemma-2-9B, Qwen2.5-14B GPTQ) were too slow at inference for their pipeline. Continual pretraining of the two LLMs on about **38 GB** of Reddit text collected via the official Reddit API converged but gave no real LB gain; they suspect it eroded instruction following.

**Assessment:** 11th is the cleanest evidence of what model size bought in this competition. takaito's own count: of the top 15 teams with writeups, the other 14 all used 8B-or-larger models, and seven of the top 8 used 14B. (The tables above show exceptions to the first half: 9th topped out at 7B, and 12th ran nothing larger than 3B online.) His reflection is that he generalised from "base BERT beats large BERT" to "small LLM is enough", and that his LLM speed-up skills lagged his BERT ones. With a 4B ceiling, three model families, example-pair TTA and pseudo-labels recovered most of the gap: 0.92734 private against the winner's 0.92930. For a real moderation team on a fixed GPU budget, this is the more transferable recipe; for a leaderboard, the 14B teams' choice was right.

#### 15th place: hasibirok0 / kfsky / Kinosuke, seven weak models and a flipped question

The [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/15th-place-solution) publishes every component. No code of theirs is public.

| Model | Training data | Public LB | Private LB | Minutes | Blend weight |
|---|---|---|---|---|---|
| Qwen3-4B, few-shot | test + train | 0.920 | 0.914 | 278 | 0.25 |
| Qwen2.5-7B, zero-shot | test + train + synthetic | 0.902 | 0.899 | 193 | 0.20 |
| Gemma2-2B classifier | test | 0.914 | 0.906 | 90 | 0.20 |
| DeBERTa-v3-base | synthetic, then test | 0.909 | 0.901 | 38 | 0.125 |
| BGE-base classifier | test | 0.903 | 0.895 | 56 | 0.075 |
| ModernBERT-base | test | 0.895 | 0.889 | 30 | 0.075 |
| E5-base retrieval | none | 0.887 | 0.877 | 15 | 0.075 |
| **Blend of global ranks** | | **0.93183** | **0.92657** | 700 | 1.0 |

*What:* two contrarian choices sit inside. They **kept** the subreddit in the prompt, and they asked Qwen3-4B whether the comment *complies* with the rule, submitting P("No"); that lifted it from 0.918 to 0.920 public for reasons they could not explain. DeBERTa was first trained on 19,000 synthetic rows (4,000 from gpt-oss-120b, 7,500 each from Qwen3-235B and Qwen3-Next-80B), worth 0.906 to 0.909. *Why it worked here:* no component passes 0.914 private, yet the blend reaches 0.92657, a lift of about 0.0126 over the best member. That is more than twice the winner's +0.0054, because the seven models differ in architecture, task and training rows. *Assessment:* both headline deltas (+0.002 and +0.003) are at the noise floor; the ensemble lift is not. The minutes sum to 700 of the 720 available, so the design was already full. The same synthetic rows did nothing for Qwen3-4B or the other classifiers, which is the more useful result: extra data helped only the models that had the least to start from.

### Change the data, not the model (12th, 13th, 17th, 18th)

![One illustrative comment through four data tricks: cross-rule negative, paraphrase, source-corpus soft label, multiple-choice pre-task](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-17.webp)

#### 12th place: losingself (solo), distil a 32B teacher into DeBERTa through the source corpus

Sources: the writeup [12th place solution](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613096) and its comments, and the repo [level14taken/jigsaw-comp](https://github.com/level14taken/jigsaw-comp). Read the repo at its **initial commit** f0fc46b: a May 2026 reorganisation deleted the submission notebook the writeup links and replaced the README with one describing a Qwen "Deep Mutual Learning" ensemble, which contradicts both the writeup and the submission notebook. The writeup plus the initial-commit [submission notebook](https://github.com/level14taken/jigsaw-comp/blob/f0fc46b6e9a802700f31ee4a4394f6e91783ff1f/dinosaur-with-deberta-large.ipynb) are authoritative.

**Find the source corpus.** *What:* a forum thread ([discussion 599517](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/599517)) pointed to a dump of about 2 million moderated Reddit comments; he did not discover it himself ("while i was casually looking at discussions", his reply to CPMP) but re-hosted it as [jigsaw-2m-reddit-unlabelled](https://www.kaggle.com/datasets/level14taken/jigsaw-2m-reddit-unlabelled). Probing showed **under 0.5%** of test bodies are missing from it. *Why:* if almost every test body is in a corpus you can label offline, you can move the expensive LLM work out of the 12-hour notebook entirely. *Assessment:* the single most important observation in his solution; everything else follows from it.

**Pick the rows with Claude Code.** *What:* 2M bodies times 6 rules is 12 million rule-body pairs, almost all negatives. He had Claude Code judge 100 comments per (rule, subreddit) and dropped subreddits under a **1%** violation rate (the repo docs use 3%), keeping **800,000** pairs. Including the low-rate subreddits hurt; keeping only bodies over 50 characters also hurt (although the repo's `final-dataset.ipynb` still filters `50 < len < 500`). The repo's sampling logs report these top sources:

| Subreddit | Rule | Claude-judged violation rate |
|---|---|---|
| anime | spoilers | 18% |
| videos | advertising | 16% |
| asoiaf | spoilers | 14% |
| personalfinance | financial_advice | 13% |
| incels | illegal_activity | 12% |
| suicidewatch | illegal_activity | 10% |

Source: [docs/FINAL_MASTER_SUMMARY.md and the repo README](https://github.com/level14taken/jigsaw-comp/blob/main/docs/FINAL_MASTER_SUMMARY.md) (3 rounds: 54 combinations, 5,400 comments, 300 violations, 5.6%). Asked by AlgerDeng whether Claude's judgements matched the labels, he answered it "was just a hunch, to pick rows most likely to be in test set", with positives around 1 to 3% of his data. *Assessment:* the filter is a cheap way to enrich rare positives so the teacher's soft labels are not 99% near-zero; the judgements themselves never touch the loss.

**Soft-label with a public teacher, pretrain DeBERTa offline.** *What:* the teacher was bibanh's public [Qwen2.5-32B GPTQ TTT notebook](https://www.kaggle.com/code/bibanh/lb-0-9-re-finetune-qwen2-5-32b-gptq) (bibanh is on next gen VNG warriors, 14th). Stage 1 pretrains DeBERTa on the 800k soft-labelled rows for 1 epoch; the writeup names BCE with `pos_weight`, while the repo's [`pretrain_only.ipynb`](https://github.com/level14taken/jigsaw-comp/blob/f0fc46b6e9a802700f31ee4a4394f6e91783ff1f/pretrain_only.ipynb) variant uses a soft-label focal loss (gamma 2) at max length 128, batch 64, lr 1e-5, embeddings frozen, so the exact shipped loss is uncertain. Stage 2, online in the submission: `deberta-v3-large` loaded from the stage-1 checkpoint, input `rule [SEP] body` (no subreddit), max length 256, batch 8, 10 epochs, AdamW lr 1e-5 with 10% linear warmup, embeddings frozen, CLS dropout 0.3, BCE, on train.csv plus all four example columns of train and test, deduplicated by lowercased text with the mean label, 80/20 split stratified by rule, best-validation-AUC checkpoint, two seeds in parallel on the two T4s. *Why:* the 32B teacher's judgement reaches the test bodies themselves, and the student only has to absorb it once. The writeup credits unlabelled data with **at least +0.012**.

![The 12th-place distillation pipeline drawn as a funnel of real counts: 12 million rule-body pairs, Claude-filtered to 800,000, soft-labelled by the public Qwen2.5-32B teacher, then DeBERTa-base public AUC rising from 0.912 to about 0.924 in about 1 hour; to the right, the final rank blend as three bars, DeBERTa-large 0.5, Llama-3.2-3B TTT 0.3, bge-base triplet 0.2](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-31.webp)

Read the funnel left to right: the LLM does its work once, offline, on rows chosen to look like the test set, and the notebook only fine-tunes an encoder. The bars show that the final is still a blend, with the encoder carrying half the weight.

| 12th milestone | Public AUC | Note | Source |
|---|---|---|---|
| DeBERTa-base, no unlabelled pretraining | 0.912 | | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613096) |
| DeBERTa-base, soft-label pretrained, 2 seeds | ~0.924 | about 1 h of submission time | writeup |
| Earlier checkpoints named in the notebook | 0.920, 0.923, 0.923 | `3-256l-1200k-920-wbce` (1.2M rows, len 256), `42-123-700k-128l-923`, `deberta-base-923-pseudo` (names only) | submission notebook |
| DeBERTa-large component | .924 / .925 | inline comments | submission notebook |
| Public Llama-3.2-3B TTT | .920 (writeup), .916 (comment) | | writeup, notebook |
| Public bge-base triplet | .907 | | writeup, notebook |
| Final rank blend | 12th private | under 6 hours total | writeup |

The +0.012 from pretraining is six times the seed noise, the largest single data effect any top-20 writeup reports. DeBERTa-large over base adds little that is measurable (.924 to .925 in his own comments), and the checkpoint names suggest 700k rows at length 128 did as well as 1.2M at 256.

**The blend.** The repo has no licence file, so all rights are reserved; below is a pseudocode paraphrase of the submission notebook's final cell ([cell 28](https://github.com/level14taken/jigsaw-comp/blob/f0fc46b6e9a802700f31ee4a4394f6e91783ff1f/dinosaur-with-deberta-large.ipynb)), not the verbatim code:

```python
# paraphrase of level14taken/jigsaw-comp (no licence: not reproduced verbatim)
triplet = read("submission_triplet.csv")   # public bge-base triplet, .907
deberta = read("submission_deberta.csv")   # soft-label-pretrained DeBERTa-large, .924
llama   = read("submission_llama.csv")     # public Llama-3.2-3B TTT, .916
for s in (triplet, deberta, llama):
    s.score = s.rule_violation.rank(average) / (len(s) + 1)
final = join_on_row_id(deberta, llama, triplet)
final.rule_violation = 0.5*deberta.score + 0.3*llama.score + 0.2*triplet.score
```

- Lines 2 to 4: three independently produced submission files; the comments are his own public-LB notes.
- Lines 5 to 6: each model's scores become ranks scaled into (0, 1), so a confident LLM and a compressed encoder contribute on the same scale; AUC only sees order, so nothing is lost.
- Line 8: fixed weights, half on the distilled encoder. No weight search was published.

The stage-2 data build is equally short: for each of the four example columns it emits `rule [SEP] example` with label 1 for positive columns and 0 for negative, then groups by the lowercased text and averages the labels, so an example that appears as both positive and negative becomes a 0.5 soft target instead of a contradiction.

The Llama component used LoRA r 64, alpha 128, dropout 0.1 on all seven projections, 1 epoch, lr 1e-4, 4-bit NF4 base, fp16, DeepSpeed ZeRO-2 across both GPUs, on train.csv plus 5% of test sampled per rule. The triplet model was bge-base-en-v1.5, max length 128, margin 0.25, lr 2e-5, 1 epoch, scoring by distance to per-rule positive and negative centroids (the notebook sets 16x augmentation; the writeup says 8x). His one tip: **bf16 on a T4 runs about 6x slower** than fp16. He finished in under 6 hours and tried a second TTT LLM in the spare 6, without time to tune it.

**Assessment:** 12th is the only top-20 entry whose main model is a distilled encoder, and the clearest case of "change the data, not the model". The gain is real (+0.012, well above noise), it is cheap at submission time, and it transfers directly to production moderation: label your own historical queue once with a big model, then serve a small one. Its fragility is that it depended on a corpus covering 99.5% of the test bodies, something few real deployments get, and on a public 32B teacher whose ceiling it inherits. Against 11th, which spent its budget on more online models, 12th spent it offline and landed one place behind using under 6 of the 12 notebook hours.

#### 13th place: ISE@JNU-1, cross-rule negatives

*What:* a comment that violates "no advertising" is almost always fine under "no spoilers", so the team *adds* copies of comments under a different rule with label 0. The [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/13th-place-solution-using-positive-examples-from) scores each model with and without the extra rows:

| Model | Public, no augmentation | Public, with it | Private, as listed | Training time |
|---|---|---|---|---|
| Qwen3-8B GPTQ-int4 | 0.922 | 0.927 | 0.923 | 8 h |
| Qwen3-1.7B GPTQ-int4 | 0.911 | 0.918 | 0.912 | 1.5 h |
| DeBERTa-base | 0.906 | 0.911 | 0.903 | 1 h |
| DeBERTa-small | 0.900 | not used | not listed | 0.5 h |

The [public notebook](https://www.kaggle.com/code/yangjiahua/finall-qwen3-8b-int4) (Apache 2.0) shows a detail the writeup leaves out: there are two versions of the trick. The DeBERTa script copies 30% of *all* rows to a random other rule. The LLM script samples only from other rules' **positives**, which makes harder negatives. The core of the second version, with comments removed:

```python
        length_rule = int(num_pos * 0.3)
...
        k = min(length_rule, len(pool))
        sampled = rng.sample(pool, k)

        for txt, original_sub in sampled:
            key = (str(txt), str(r))
            if key not in used_keys:
```

- `num_pos` is the number of violating comments under rule `r`, so each rule gains 30% as many new negatives as it has positives.
- `pool` holds the deduplicated violating comments of every *other* rule. These read like rule-breaking text, so the model cannot pass by judging tone.
- `used_keys` skips a pair that already carries a real label, so an invented 0 never overwrites a labelled 1.

Training is a LoRA of r = 32 for 2 epochs at lr 3e-4, and the blend is 0.45 / 0.20 / 0.23 / 0.12 on global ranks (Qwen3-8B, Qwen3-1.7B, DeBERTa-base, the small model). *Why it worked here:* four of the six rules have no training rows outside the test examples, and the model must read the *rule*, not only the comment. A negative that is a violation of something else forces that. *Assessment:* +0.005 to +0.007 public on three different models is more than twice the seed noise, and consistent, which makes this the best-supported augmentation in the top 20. The private column has no baseline beside it, so the private gain is unknown. Synthetic comments from Gemini and Qwen helped on one hidden rule only (Qwen2.5-14B from 0.886 to 0.888) and hurt on the others.

#### 17th place: Ebi (solo), paraphrase inside the run

*What:* Qwen3-32B AWQ, served by vLLM across both T4s, rewrites each training body once, with a separate instruction for each rule and each label ("keep its advisory nature about investments" for a financial violation). Then phi-4, Qwen2.5-14B and Qwen3-14B are trained with QLoRA on real plus paraphrased rows. The writeup is short, so the detail comes from the [submission notebook, version 270004249](https://www.kaggle.com/code/ebinan92/18th-solution/notebook?scriptVersionId=270004249) (Apache 2.0). The merge step:

```python
    df1 = pd.read_csv("new_train.csv")
    df2 = pd.read_csv("orig_train.csv")
    df3 = pd.read_csv("paraphrased_train.csv")
...
    df = pd.concat([df1, df2, df3], ignore_index=True)
    print(f"combined: {len(df)}")
    df = df.drop_duplicates(subset=["rule", "body", "rule_violation"])
```

- `new_train.csv` is the test file's four example columns, melted into labelled rows. This is where the 17th-place training data comes from.
- `orig_train.csv` is the train bodies plus train.csv's own examples.
- `paraphrased_train.csv` is one rewrite of each `new_train.csv` row, sampled at temperature 0.8. Only the test examples are paraphrased.
- The dedup key includes the label, so a comment with both labels stays in twice.

Each model trains with Unsloth across both GPUs: r = 24, lr 2e-4, 1 epoch, effective batch 16, 512 tokens, one seed each. The three P(Yes) columns are averaged with equal weights. Read the linked version, not the notebook's newest one: the newest has the paraphrase merge commented out and switches on the Muon optimizer that the writeup lists as a failure. *Why it might work:* one epoch over a few thousand rows is little signal, and a rewrite gives a second view of each label. *Assessment:* no with/without score was published, so the paraphrase gain is unknown, and he fell from public 11th to private 17th. Three 14B models put him in the top 8's weight class; what he lacks next to 2nd, who ran two 14Bs plus two smaller models, is label cleaning, and the 32B rewriting pass uses hours that others spent on more models.

#### 18th place: YF, a multiple-choice question before the Yes/No

*What:* stage 1 turns each violating comment into a 4-option question, "which one of the following options violates the rule?", using the 3 most similar non-violating comments under the same rule as distractors. Stage 2 continues from those weights to the usual Yes/No answer. The team measured it on a leak-free local split: train bodies that never appear as examples. The full table from the [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/18th-place-solution), with the gain computed by us:

| Model, seed | Yes/No only | Two stages | Gain |
|---|---|---|---|
| Qwen3-4B-Instruct-2507, 1337 | 0.7363 | 0.7414 | +0.0051 |
| Qwen3-4B-Instruct-2507, 3407 | 0.6537 | 0.7448 | +0.0911 |
| Llama-3.1-8B-Instruct, 3407 | 0.7365 | 0.7443 | +0.0078 |
| Llama-3.1-8B-Instruct, 340 | 0.7218 | 0.7511 | +0.0293 |
| Qwen3-8B, 1337 | 0.7260 | 0.7434 | +0.0174 |
| Qwen3-8B, 1237 | 0.7294 | 0.7488 | +0.0194 |
| **Ensemble** | **0.7515** | **0.7610** | **+0.0095** |

![Dumbbell chart of local ROC AUC for six model seeds and their ensemble, single-stage against two-stage: every seed improves, by 0.005 to 0.029 except one weak Qwen3-4B seed that jumps from 0.6537 to 0.7448, and the ensemble moves from 0.7515 to 0.7610](/imgs/blogs/kaggle-jigsaw-agile-community-rules-solutions-35.webp)

Look at the hollow dots first. The biggest gain, +0.0911, starts from one bad seed; without it the average gain is 0.0158, and the ensemble keeps 0.0095. The two-stage dots also sit closer together, 0.7414 to 0.7511, so the pre-task mostly removes unlucky runs. None of these numbers compare to leaderboard AUC: the split keeps only comments that no example leaks.

The distractor picker, from the [public notebook](https://www.kaggle.com/code/xzwyyds/18th-place-solution) (Apache 2.0, `prepare_single4_data.py`, comments removed):

```python
            sorted_pairs = sorted(zip(similarities, other_samples), key=lambda x: x[0], reverse=True)
...
            for similarity, candidate in sorted_pairs:
                if similarity < 0.5:
                    break
                if candidate['index'] not in selected_indices and candidate['rule_violation'] == 0:
...
                    options.append(candidate['body'])
                    labels.append(candidate['rule_violation'])
                    selected_indices.append(candidate['index'])
                    negative_sample_count += 1
                    if negative_sample_count == 3:
                        break
```

- `similarities` are cosines between Qwen3-Embedding-8B vectors, so the loop walks from the closest comment under the same rule outwards.
- `similarity < 0.5` stops the search: a distractor that is not similar teaches nothing, and a question that cannot find three is dropped.
- `rule_violation == 0` keeps only non-violating candidates, so exactly one option is correct.
- Questions are capped at a quarter of the row count. The writeup says stage 2 uses only the rows left over, but the published 4B and Llama script loads the full training set again (`data/train.parquet`), so every row gets a Yes/No pass.

Two more details are only in the code. Labels are averaged per (rule, body) and rows between 0.3 and 0.7 are thrown away. And the Qwen3-8B prompt carries a hand-written list of "common signals" per rule, including the four hidden ones, which was possible because the forum had already revealed them (section 9). The blend is 0.33 Qwen3-4B, 0.33 Llama, 0.34 Qwen3-8B on global ranks. *Why it worked here:* ranking one violation above three near-misses is close to what AUC measures, and the retrieval step picks the pairs a model is most likely to order wrongly. *Assessment:* they rose 11 places, the most in the top 20, with nothing larger than 8B, and this is the only pre-task in the top 20 with a multi-seed ablation. The gain is real but smaller than one seed suggests, and it was measured on the two train rules, not the hidden four. It transfers well to moderation: near-miss pairs are what human reviewers argue about.

### The four in ranks 11 to 20 without writeups

next gen VNG warriors (14th), PPD (16th), Fidel Escalona (19th) and Artem Silevich (20th) published no solution post that a forum scan or web search found, and a search of their members' public Kaggle notebooks turned up no final submission either. bibanh of next gen VNG warriors did publish five notebooks in August 2025, all built around Qwen2.5-32B, among them the one 12th used as its teacher; they predate the final by two months, so they say nothing certain about it.

### Below the top 20: eleven more writeups

Ranks are from the final leaderboard API; several post titles differ by a few places.

- **TTT LLM plus encoders, the common silver and bronze recipe.** 37th, Mastercard AIG, ensembled triplet-trained bi-encoders, cross-encoders with cross-rule negatives, and a GPTQ Qwen2.5-7B LoRA scored by log P(Yes). 147th, ymdnoyk, blended Qwen2.5-7B, Llama3.2-1B, bge-base and DeBERTa-v3 and found larger LLMs better. 173rd, Athar Sayed, paired a few-shot Llama 3.2 3B with two DeBERTa-v3-base runs, DistilRoBERTa and a Qwen3 0.6B kNN, plus URL keywords. 188th, stefanoclss, rank-blended a DeBERTa-v3-large with supervised contrastive loss, a Llama-3.2-3B TTT LoRA and a kNN. 251st, WOOSUNG YOON, blended Qwen 4B, Llama 3B, Ettin 400M and mmBERT and concluded that model size beat model count.
- **Retrieval at test time.** 122nd, Chris Deotte (titled 120th), retrieved the 2 most similar positive and negative examples per row, ran 4x TTA, and let Qwen2.5-32B re-rank the 20% most uncertain rows.
- **External or synthetic data.** 144th, masspeaks, collected 65,000+ Reddit comments from 24 subreddits and pseudo-labelled them for a DeBERTa-Large-led ensemble. 182nd, kyotoman, pretrained Qwen3-1.7B on about 6,000 synthetic rows written by gpt-5-mini and filtered by gemini-2.5-flash. 189th, jiahaopengX, added synthetic datasets and example re-pairing to a public ensemble with a Qwen2.5-14B LoRA.
- **No LLM at inference.** 1144th, bluebalam, fine-tuned multilingual-e5-base as a ranker and fed its embeddings to tree classifiers: 0.89437, 3.76% below the winner on CPU-friendly compute.
- **Image only.** 159th, team 1024, posted a single diagram titled "Multi-LLMs Ranking Ensemble".

With the 15 in the top 20, that is **26 solution writeups found, all covered** in sections 6 to 8, plus the one post-deadline follow-up on 6th place.

## 9. What the forum taught everyone

**Train on test.** neibyr's grey-area thread and 0.878 notebook defined the competition. Monnu's earlier "Qwen2.5 LoRA Finetune Baseline LB 0.872" used a 32B model trained offline; a 0.5B model trained on the test examples beat it. That gap is the TL;DR in two numbers.

**The hidden rules did not stay hidden.** c-number proposed encoding characters of the hidden rule text into the score, shlomoron organised a joint probing effort (one submission per character), and "The rules are revealed" posted all six: no advertising and no legal advice (the two seen in train), and no financial advice, no medical advice, no promotion of illegal activity, no spoilers. For hosts, a hidden prompt behind a scored leaderboard is not hidden.

**Is 0.931 a ceiling?** No: the best public score ended at 0.93476. Chris Deotte, who asked, joined for the last 10 days and finished 122nd with a pipeline built from public notebooks of 3B size and below, re-ranked by a 32B model. Most teams that broke 0.931 trained bigger models, or many more of them, on the test examples; 12th did it with a distilled encoder.

**Contradictions, with sources.**

- **Pseudo-labels:** helped 4th (~+0.004, inside a two-stage recipe whose single-stage parts are within twice the seed noise), 11th (+0.00155) and 12th; failed for 8th and 17th, and 9th's two-stage training did not work.
- **Per-rule versus global ranking:** 1st, 5th and 7th rank-normalised within each rule (1st reports a consistent gain); 2nd and 3rd simply averaged probabilities; 8th found global ranking better (no numbers published, and its later notebook ranks within rules); 9th found rule-based weighting did not help; 7th argued per-rule ranking does not change the metric. For a single model, 7th is right, since AUC is rank-invariant within a rule; for a blend, ranking changes how much each model counts in each rule, and whether that helps depends on the models.
- **Subreddit:** +0.007 from dropping it for 7th; 15th kept it.
- **Synthetic data:** +0.003 public for 15th's DeBERTa, +0.008 public for 182nd's Qwen3-1.7B (0.903 to 0.911), and in 17th's final without a published delta; hurt 7th; helped 13th on one hidden rule and hurt the others. The smaller the model, the more it helped.
- **Local CV:** 7th saw no correlation with the leaderboard; 2nd and 18th built local splits and relied on them.

## 10. What did not work

| Tried | Reported by |
|---|---|
| Synthetic training data | 7th; 13th (all but one hidden rule); 15th (for TTT) |
| Qwen3-32B trained on train data only | 7th |
| Models above 4B in a small-model stack | 11th; 15th (rejected for time) |
| Continued pretraining on about 38 GB of Reddit | 11th |
| Semantic example matching, rule-specific prompts, label smoothing, layer freezing | 9th |
| Rule-based ensemble weighting, within-rule ranking | 9th; 8th |
| Weight optimisation, EMA, chain-of-thought prompts | 15th |
| Muon optimizer, few-shot LLM-written rows | 17th |
| ArcFace with per-rule classes | 3rd |

Two patterns stand out. Chain-of-thought and longer prompts lost to a single answer token: the task needed a score, not reasoning. And added data paid only in special cases: synthetic rows gave small public gains to small models (15th, 182nd) and nothing or worse to larger ones (7th, 13th), while re-using the *test set's own* examples, as in 13th's cross-rule negatives and 18th's multiple-choice questions, gave larger and more consistent gains. The one large external-data success, 12th, found the exact corpus the test came from.

## 11. Lessons that transfer

1. **When the test set ships labelled examples, test-time training is the model.** A 0.5B model trained on them beat a 32B trained without, and all 15 top-20 teams with a writeup built on it.
2. **Read a classifier from one token.** Mask the loss to the answer, read Yes-versus-No log-odds with `forward()` (1st, 4th). Faster to train, and a continuous score is what AUC needs.
3. **Delete shortcut features and vote out conflicting labels.** Subreddit removal (+0.007 for 7th, "significant" for 1st) and majority voting (2nd, 7th, 8th) cost nothing. Note the winner did not vote-clean: his dedup key kept conflicting labels, so cleaning is cheap insurance, not the source of the top score.
4. **Match the blend to the metric.** With per-rule AUC, test within-rule ranking against global ranking before averaging; 1st reported a gain, 8th claimed the opposite without numbers, and 2nd placed with a plain equal-weight probability mean.
5. **Engineer for the box.** Two models in parallel (one per T4), length-sorted inference, 4-bit weights, headroom against crashes. Fitting a 14B model was the line between the top 8 and the rest.

### If you enter a competition like this

- Read the test file's columns before the train file's: what labelled signal ships with the test rows?
- Build the in-notebook training loop first, with a timer, and measure throughput per model size on the real hardware.
- Decide whether the public leaderboard is valid validation (random split, large test) or build a leak-free local split.

Related: [LMSYS Chatbot Arena](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions) (big models on the same two T4s), [MAP misconceptions](/blog/machine-learning/learn-from-kaggle/kaggle-map-student-math-misunderstandings-solutions) (noisy labels, a narrow leaderboard), [Make Data Count](/blog/machine-learning/learn-from-kaggle/kaggle-make-data-count-solutions).

## References

Ranks and scores come from Kaggle's LeaderboardService API.

**Competition**

- [Competition overview](https://www.kaggle.com/competitions/jigsaw-agile-community-rules)
- [Leaderboard](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/leaderboard)
- [Writeups](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups)
- [neibyr train-on-test](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/598099)
- [c-number probing](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/604092)
- [shlomoron joint probing](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/607118)
- ["The rules are revealed"](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/607941)
- [monnu baseline](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/591445)
- [Chris Deotte ceiling](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/610635)
- [Psi labelling](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613100)
- [Host's statement on the subreddit column](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/591160#3254380)
- [Let's discuss the goal of the competition](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/596670)
- [Source-corpus thread](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/599517)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Guanshuo Xu | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/1st-place-solution) · [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613305) | [notebook](https://www.kaggle.com/code/wowfattie/notebookc4e4a9206d) · [1st-place-code](https://www.kaggle.com/code/wowfattie/1st-place-code) | none found |
| 2nd | ^^ | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/2nd-place-solution) · [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/614279) | [4-LLMs ensemble](https://www.kaggle.com/code/yaoqingjin/4-llms-ensemble) | none found |
| 3rd | Sergio Manuel Papadakis | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/3rd-place-solution) · [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613324) | [notebook](https://www.kaggle.com/code/socom20/t73t74-ens-7b-9b-unsloth-qwen14bx4-qwen8bx1-qwen7) · [inference notebook](https://www.kaggle.com/code/socom20/3rd-place-solution) · [pretraining notebook V82](https://www.kaggle.com/code/socom20/jigsaw-pretraining-v82?scriptVersionId=271410187) · [pretrained Qwen3-14B LoRA dataset](https://www.kaggle.com/datasets/socom20/jigsaw-t73-c469-qwen3-14b-us4bit) | none found |
| 4th | Dream Team | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/4th-place-solution) · [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613473) | [solution notebook](https://www.kaggle.com/code/rusalmighty/jigsaw-4th-place-solution) · [SALSA repo](https://github.com/dreamgroupai-ai/SALSA) | [SALSA paper](https://arxiv.org/abs/2510.22691) |
| 5th | Flash | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/5th-place-solution-diverse-ensemble) · [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613421) | [final notebook](https://www.kaggle.com/code/kishanvavdara/5th-place-solution-diverse-ensemble) · [Qwen2.5-32B similarity sampling](https://www.kaggle.com/code/kishanvavdara/qwen2-5-32b-simliarity-based-sampling) | none found |
| 6th | ducnh279 | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/6th-place-solution) · [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613150) | [final submission notebook](https://www.kaggle.com/code/ducnh279/6th-place-solution-deep-mutual-learning) · [two-peer dev notebook](https://www.kaggle.com/code/ducnh279/dml-qwen3-14b-qwen2-5-14b) | none found |
| 7th | ktr | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/7th-place-solution) · [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613215) | [submission notebook](https://www.kaggle.com/code/kcotton21/jigsaw-acrc-7th-place-private-0-92760) · [source repo](https://github.com/ktrw1011/jigsaw-acrc-7th-place) · [data.py](https://github.com/ktrw1011/jigsaw-acrc-7th-place/blob/main/jigsaw/src/jigsaw/data.py) · [model.py](https://github.com/ktrw1011/jigsaw-acrc-7th-place/blob/main/jigsaw-llm/src/jigsaw_llm/model.py) · [inference.py](https://github.com/ktrw1011/jigsaw-acrc-7th-place/blob/main/jigsaw-llm/src/jigsaw_llm/inference.py) | none found |
| 8th | Reddit comment moderators | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/8th-place-solution-qwen3-14b3-llama2-13b1-b) · [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613195) | [train-and-infer pipeline](https://www.kaggle.com/code/muyouqian4/ex-qwen3-2-llama2-llama3-da-qwen3-llama3) · [giga-ensemble-top-932](https://www.kaggle.com/code/williamwu88/giga-ensemble-top-932) · [mega-ensemble-with-930](https://www.kaggle.com/code/justforfun44/mega-ensemble-with-930) · [1003-extra-data03 dataset](https://www.kaggle.com/datasets/muyouqian4/1003-extra-data03) | none found |
| 9th | lllleeeo + mango | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/9th-place-solution) · [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613185) | [jigsaw-ensemble-all](https://www.kaggle.com/code/mango789/jigsaw-ensemble-all) | none found |
| 10th | Nikita Babych | none | none public | none found |
| 11th | takaito / Muj!rush! / yukko08 / S4nkurero | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/11th-place-solution) · [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613506) | none public | [retrospective (Japanese)](https://takaito0423.hatenablog.com/entry/2025/12/29/000232) · [Osaka 2025 #3 talk](https://speakerdeck.com/takaito/guan-xi-kagglerhui-jiao-liu-hui-in-osaka-2025-number-3) · [Kanto #5 talk](https://speakerdeck.com/takaito/di-5hui-guan-dong-kagglerhui-2025nian-nikai-cui-saretakagglekonpenozhen-rifan-ri) |
| 12th | losingself | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/12th-place-solution) · [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613096) | [level14taken/jigsaw-comp](https://github.com/level14taken/jigsaw-comp) · [submission notebook](https://github.com/level14taken/jigsaw-comp/blob/f0fc46b6e9a802700f31ee4a4394f6e91783ff1f/dinosaur-with-deberta-large.ipynb) · [pretrain_only.ipynb](https://github.com/level14taken/jigsaw-comp/blob/f0fc46b6e9a802700f31ee4a4394f6e91783ff1f/pretrain_only.ipynb) · [jigsaw-2m-reddit-unlabelled](https://www.kaggle.com/datasets/level14taken/jigsaw-2m-reddit-unlabelled) | [repo summary](https://github.com/level14taken/jigsaw-comp/blob/main/docs/FINAL_MASTER_SUMMARY.md) |
| 13th | ISE@JNU-1 | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/13th-place-solution-using-positive-examples-from) · [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613265) | [submission notebook](https://www.kaggle.com/code/yangjiahua/finall-qwen3-8b-int4) | none found |
| 15th | hasibirok0 / kfsky / Kinosuke | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/15th-place-solution) · [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613611) | none public | none found |
| 17th | Ebi (titled 18th) | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/18th-solutionprivate-11th) · [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613071) | [submission notebook](https://www.kaggle.com/code/ebinan92/18th-solution/notebook?scriptVersionId=270004249) | none found |
| 18th | YF | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/18th-place-solution) · [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/617588) | [submission notebook](https://www.kaggle.com/code/xzwyyds/18th-place-solution) | none found |
| 37th | Mastercard AIG | [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/743184) | [arorashivam2015/Hackathons, Kaggle_Jigsaw](https://github.com/arorashivam2015/Hackathons/tree/main/Kaggle_Jigsaw) | none found |
| 122nd | Chris Deotte (titled 120th) | [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613168) | none public | none found |
| 144th | masspeaks (titled 142th) | [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613720) | none public | none found |
| 147th | ymdnoyk | [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/614143) | none public | none found |
| 159th | team 1024 | [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/665704) | none public | none found |
| 173rd | Athar Sayed (titled 166th) | [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613090) | none public | none found |
| 182nd | kyotoman (titled 175th) | [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613129) | none public | none found |
| 188th | stefanoclss | [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613131) | none public | none found |
| 189th | jiahaopengX (titled 197th) | [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613108) | none public | none found |
| 251st | WOOSUNG YOON | [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613320) | none public | none found |
| 1144th | bluebalam | [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/fast-and-simple-ranker-embeddings-classifier) · [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/618866) | none public | none found |
| 6th follow-up | yangjiahua | [discussion](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/614439) | [jigsaw-dml-no-subreddit-dataaugment](https://www.kaggle.com/code/yangjiahua/jigsaw-dml-no-subreddit-dataaugment) | none found |

No writeup found: 10th, 14th, 16th, 19th, 20th.

**Public notebooks the teams built on**

- [neibyr, train on test data (LB 0.878)](https://www.kaggle.com/code/neibyr/lb-0-878-train-on-test-data-qwen2-5-0-5b)
- [mks2192, one-epoch Llama-3.1-8B](https://www.kaggle.com/code/mks2192/jigsaw-llama3-1-8b-instruct-training-one-epoch)
- [datafan07, triplet and FAISS](https://www.kaggle.com/code/datafan07/jigsaw-speed-run-10-min-triplet-and-faiss)
- [nghiahoangtrung, triplet and FAISS](https://www.kaggle.com/code/nghiahoangtrung/jigsaw-speed-run-10-min-triplet-and-faiss)
- [fuumin621, Qwen2.5 LoRA baseline](https://www.kaggle.com/code/fuumin621/qwen2-5-lora-finetune-baseline-training)
- [wasupandceacar, Llama-3.2-3B pseudo-training](https://www.kaggle.com/code/wasupandceacar/jigsaw-pseudo-training-llama-3-2-3b-instruct)
- [barnobarno, test-time training](https://www.kaggle.com/code/barnobarno/test-time-training-tt)
- [nahidhossainredom, DeBERTa-v3-base](https://www.kaggle.com/code/nahidhossainredom/deberta-v3-base-3-epochs-lb-0-906)
- [daylighth, DeBERTa-small](https://www.kaggle.com/code/daylighth/acrc-deberta-small-2epochs-1hr)
- [bibanh, Qwen2.5-32B GPTQ](https://www.kaggle.com/code/bibanh/lb-0-9-re-finetune-qwen2-5-32b-gptq)
- [Unsloth classification notebook](https://colab.research.google.com/github/timothelaborie/text_classification_scripts/blob/main/unsloth_classification.ipynb)

**Papers**

- [Deep Mutual Learning (Zhang et al., 2017)](https://arxiv.org/abs/1706.00384)

**Related posts on this blog**

- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [AIMO Progress Prize 1](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-1-solutions)
- [ARC Prize 2024](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2024-solutions)
- [LMSYS Chatbot Arena](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions)
- [MAP misconceptions](/blog/machine-learning/learn-from-kaggle/kaggle-map-student-math-misunderstandings-solutions)
- [Make Data Count](/blog/machine-learning/learn-from-kaggle/kaggle-make-data-count-solutions)
- [Unsloth VRAM budget and export](/blog/machine-learning/open-source-library/unsloth-vram-budget-and-export)
- [Knowledge distillation fundamentals](/blog/machine-learning/edge-ai/knowledge-distillation-fundamentals)
