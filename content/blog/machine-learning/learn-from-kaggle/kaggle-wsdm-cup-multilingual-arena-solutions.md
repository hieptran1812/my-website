---
title: "WSDM Cup Multilingual Chatbot Arena: what the top 20 carried over from LMSYS, and what multilinguality changed"
date: "2026-10-28"
publishDate: "2026-10-28"
description: "The LMSYS sequel went binary, multilingual and out-of-time. Eight of the top twenty teams published, almost all ran a distilled Qwen2.5-14B, and 0.008 accuracy separated 1st from 20th. Every published idea, and the few that moved the needle."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "preference-modeling", "knowledge-distillation", "pseudo-labeling", "multilingual", "vllm", "quantization", "chatbot-arena"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 27
---

Six months after the LMSYS Chatbot Arena competition closed, Kaggle ran it again with three changes. The target went binary: ties were removed, so the model only had to say whether response A or response B won. The metric went from log loss to plain accuracy. And the data went multilingual, with a final test set made of Arena battles that did not exist yet when submissions closed. The WSDM Cup 2025 drew 950 teams and produced the most compressed leaderboard in this series: the winner scored 0.716092, second place 0.716047, and the 20th team 0.708127.

That compression is the story. When the previous competition's winners open-source their code and checkpoints, the starting line moves for everyone. What separated teams was not a new idea about preference modelling. It was how much model you could fit into two T4 GPUs, how clean your labels were, and where you spent the last hour of the clock.

> **TL;DR**
> - **Winner:** whitefebruary (Michael Pieler and Max), 0.716092 accuracy, by stacking LMSYS 1st place's distillation recipe on LMSYS 2nd place's padding-free inference engine, with Qwen2.5-14B as the student and five Qwen2.5-72B folds as teachers.
> - **Decisive lever:** model fit. A 14B model distilled from 72B teachers, run fast enough to afford a second pass on the rows it was unsure about. Synthetic multilingual data was the second lever.
> - **The one lesson:** a sequel is won by whoever reuses the last competition's open winners fastest and then fixes their labels. Eight of the nine teams that published trained on soft or pseudo labels.

![The lever strip: of Data, Retrieval, Model fit, Test-time compute and Metric insight, model fit is lit as the decisive lever and data as the secondary one](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-1.webp)

The strip above is the frame this series uses: every competition is decided by one of five levers. Here the lit one is model fit (distil a big judge into a small one, quantise it, run it inside the notebook), with data second because the top two teams both generated tens of thousands of new multilingual battles. This post reads best after [the LMSYS Chatbot Arena solutions](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions); if the notebook format is new to you, start with [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work).

## The task in 60 seconds

Imagine sitting next to someone using Chatbot Arena. They type one prompt, often not in English. Two anonymous chatbots answer side by side, and the person clicks the one they prefer. Your job is to guess which one they clicked, for thousands of battles, without seeing who answered.

Formally: each row has a `prompt`, a `response_a` and a `response_b`; predict `winner`, either `model_a` or `model_b`. Conversations are single turn. Training rows also carry `model_a`, `model_b` (the chatbot names) and `language`; test rows do not.

![The notebook budget drawn to scale: two T4 GPUs with 16 GB each and no internet, a 4.75 hour training-phase limit against a 12 hour forecasting limit, and roughly 10,000 historical test rows against up to 25,000 new ones](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-2.webp)

The budget card above is the constraint every technique answers to. Submissions were Kaggle notebooks with the internet off. In the training phase a notebook had 4.75 hours to score about 10,000 historical battles. After the deadline on 2025-02-03, selected notebooks were re-run once, with a 12 hour limit, on newly collected Arena battles, "at most 25,000 rows". That re-run produced the private leaderboard. Third place budgeted 265 and 690 minutes for the two phases and measured about 70,000 tokens per minute for a 14B model on the two T4s.

Those numbers make the problem concrete. If rows averaged 3,000 tokens, one pass over 25,000 of them would take around 1,070 minutes of prefill alone. Everyone had to truncate, sort, quantise and choose.

![An illustrative training row: a short German prompt, a concise German answer A, a long English answer B, the winner column as target, and the model and language columns marked as training-only](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-3.webp)

The row above is illustrative, not from the dataset. The prompt is German; A answers in German and stops, B answers in English at length. A human who asked in German probably prefers A, and a model that learned "longer wins" from English battles gets it wrong. The bottom strip shows the input format nearly every top team converged on: prompt and both responses concatenated, each truncated from the middle so the opening and ending of every field survive.

The training file had about 48,000 rows. Outside data was fair game, and every serious team used a lot of it: the LMSYS 55k and 33k Arena sets, preference datasets such as UltraFeedback, and open-model response sets posted to the forum. Prizes totalled USD 50,000, from USD 12k for first to USD 8k for fifth.

## The metric: accuracy, and why it compresses everything

LMSYS used log loss over three classes, which rewards calibrated probabilities. WSDM used accuracy over two:

$$
\text{accuracy} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{1}\left[\hat{y}_i = y_i\right], \qquad \hat{y}_i = \begin{cases} A & \text{if } p_i(A) \geq 0.5 \\ B & \text{otherwise} \end{cases}
$$

Here $N$ is the number of test rows, $y_i$ the human's choice and $p_i(A)$ the model's probability that A won. Everything the model knows about a row collapses into which side of 0.5 it lands on.

![A toy batch of eight rows scored for accuracy: five correct gives 0.625, and nudging one prediction from 0.51 to 0.49 flips it and lifts accuracy to 0.750](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-4.webp)

In the toy batch above, five of eight rows are right, so accuracy is ${5/8 = 0.625}$. Row 1 at $p(A) = 0.90$ and row 8 at $p(A) = 0.51$ count exactly the same. Nudge row 8 to 0.49 and the prediction flips to B, the truth, and accuracy jumps to ${6/8 = 0.750}$. All of the action lives near 0.5.

The top teams exploited two consequences. Calibration work from LMSYS stopped paying: temperature scaling cannot change a single prediction. And the rows near 0.5 are the only rows where extra compute can change the score. A second model applied to a row scored 0.95 is wasted; applied to a row at 0.52, it is the whole game. Seven of the nine published solutions spend extra compute only where the model is unsure.

The flip side is noise. Ranks 1 to 20 span ${0.716092 - 0.708127 \approx 0.008}$ accuracy. If the forecasting set was near its 25,000-row ceiling (its actual size was never confirmed), that is about 200 rows. First and second differ by 0.000045, about one row in 22,000.

## What made it hard

**The notebook, not the cluster.** Training was unconstrained (4th used 40 A100s), but inference had to fit on two T4s. A Qwen2.5-72B judge was the best model anyone trained, and nobody could run it at test time.

**Labels from strangers.** Arena votes are noisy, so some training labels are plain wrong.

**Multilinguality with an English-heavy supply.** The extra labelled data that made LMSYS work is mostly English, so multilingual pairs had to be generated and pseudo-labelled.

**A test set from the future.** The private board came from battles collected after the deadline on a live public Arena, a true out-of-time test that made the public board a weak guide. A forum thread worried that competitors could vote in that Arena; the concern was never resolved in public.

## The top-20 scorecard

The leaderboard API returns `0.000000` for every public score in this competition, so its "public rank" is an artefact of sorting zeros and no rank movement can be computed. The public column below uses only scores teams reported in their own posts.

| Rank | Team | Private (accuracy) | Public, self-reported | Key idea | Source |
|---|---|---|---|---|---|
| 1 | whitefebruary (Michael Pieler, Max) | 0.716092 | n/a | 72B teachers distilled into Qwen2.5-14B; padding-free inference | [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/569902) |
| 2 | zhudong1949 (solo) | 0.716047 | 0.709 | LMSYS checkpoints; 95k pseudo-labels; English then multilingual | [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567948) |
| 3 | PLaMo 1000000B (RihanPiggy, solo) | 0.714967 | n/a | A/B-token causal LM under vLLM; self-distillation | [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567584) |
| 4 | HKUST-GZ DSA KiMi Lab (HengweiDAI, solo) | 0.714067 | 0.703 | Per-stage losses; GPTQ 8-bit chosen by CV | [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/568522) |
| 5 | Just doing (five members) | 0.712627 | 0.706812 | LoRA r=64; hard then soft labels | [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567856) |
| 6 | Oh Your Mercy Never Fails | 0.712582 | n/a | 560k pairs pseudo-labelled by a 9B | [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567600) |
| 7 | Team Turing (Trushant Kalyanpur, Raja Biswas) | 0.712222 | n/a | Cascade 9B, 14B, then 32B or 24B | [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567589) |
| 8 | sayoulala | 0.712042 | n/a | LMSYS 1st-place author | no writeup |
| 9 | quenn | 0.711817 | n/a | unknown | no writeup |
| 10 | tascj | 0.711817 | n/a | LMSYS 2nd-place author | no writeup |
| 11 | Evalthon | 0.711412 | n/a | unknown | no writeup |
| 12 | monsaraida (solo) | 0.710872 | n/a | QLoRA r=8; snip marker; model-name head | [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567614) |
| 13 | x-creative | 0.710737 | n/a | unknown | no writeup |
| 14 | Takoi | 0.709432 | n/a | unknown | no writeup |
| 15 | KYRL | 0.709252 | n/a | unknown | no writeup |
| 16 | Tilbur | 0.708802 | n/a | unknown | no writeup |
| 17 | yukichi0403 | 0.708667 | n/a | unknown | no writeup |
| 18 | zxc123cc | 0.708442 | n/a | unknown | no writeup |
| 19 | Shaomu & Shiyi | 0.708172 | n/a | unknown | no writeup |
| 20 | RankMe | 0.708127 | n/a | unknown | no writeup |

Eight of twenty teams published: ranks 1 to 7 and 12 (7th's post is on the forum though the API lists no link). Ranks 9 and 10 share a displayed score; gold went to the top 11. Searching the whole board, the writeups tab and all 123 forum topics turned up one more: **34th place, nkcs (0.705157)**. That makes **9 writeups found, all covered** in this post: seven from the top 10 in depth, 12th and 34th in a shorter section, and ranks 8 to 10 marked "no writeup".

## The landscape

![Technique matrix for the nine teams with writeups, with a recounted N of 9 per technique](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-9.webp)

The matrix above is the most useful single picture of this competition. Counts are out of the nine teams that published; a "?" cell means the writeup does not say, and it is not counted as a yes.

**Table stakes:**

- **Qwen2.5-14B-Instruct as the main model.** Six writeups name it (1st, 3rd, 5th, 6th, 7th, 12th); 4th says only "a 14B model", though its dataset class is named `qWenSFTDataset`. Second place kept the LMSYS-trained Gemma-2-9B and ArmoRM-Llama3-8B it started from. Gemma-2-9B, the LMSYS workhorse, survives in four finals (2nd, 6th, 7th, 34th), and in 6th only as a helper.
- **LMSYS data as extra labels:** nine of nine; 2nd inherited it through its checkpoints.
- **Soft or pseudo labels:** eight of nine; only 12th stayed on hard labels.
- **Both A/B orders in training**, often in the same batch or gradient step.
- **Extra compute on uncertain rows only:** seven of nine.

**What separated the top 3.** Two things appear only at the very top: an engineered inference path (tascj's padding-free kernels for 1st and 2nd, vLLM for 3rd's causal LM) that bought room for a 14B model plus a second pass, and deliberate label cleaning (1st hand-corrected teacher-human disagreements; 3rd self-distilled). Yet 1st to 6th spans only 0.0035.

**Where the writeups contradict each other:**

| Question | Yes | No |
|---|---|---|
| Swapped-order TTA helps? | 1st, 3rd, 12th (on uncertain rows); KYRL's lhwcv | 6th: "no measurable impact" |
| 70B distillation worth it? | 1st, 4th; 6th for Gemma | 6th for Qwen2.5-14B; 3rd (self-distillation matched); 5th never distilled |
| A second epoch? | 4th, CV up | 5th, LB down |
| Longer context? | 3rd used about 6,144 input tokens | 5th: 8,192 hurt LB; 6th: nothing past 2,500 |
| Chain of thought? | 5th +0.003, not shipped; 3rd +0.001 to 0.002 with timeouts | 1st, 6th |
| Merging? | 1st: linear merge of full fine-tunes | 6th: LoRA merge degraded badly |

With a spread this small, a +0.002 on one team's CV and a -0.003 on another's public board are both inside the noise of a 10,000-row public set.

## The winning solution, explained

The intuition: in LMSYS, sayoulala won by distilling giant teachers into a small student, and tascj placed second with an inference engine fast enough to run big models in time. Whitefebruary took both, swapped in a stronger, more multilingual base, and added what LMSYS did not need: multilingual training data that looked like the test.

![First place's pipeline: preference pretraining, five 72B teacher folds on 80k cleaned rows, distillation into Qwen2.5-14B with extra soft-labelled data sets drawn to scale, a linear merge, and a two-pass inference with the second pass on the 33% most uncertain rows](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-6.webp)

The pipeline above has three training stages and two inference passes.

**Stage 1, preference pretraining.** Student (Qwen2.5-14B-Instruct) and teacher (Qwen2.5-72B-Instruct) first train on `mlabonne/orpo-dpo-mix-40k` and `opencsg/UltraFeedback-chinese` (50k) with a two-class `ForSequenceClassification` head. Full-parameter training under DeepSpeed ZeRO-3, peak learning rate 4e-6; fields truncated proportionally from the middle; both A/B orders in the same gradient step.

**Stage 2, the teachers.** Five folds of Qwen2.5-72B train on the Arena 55k set (57k rows) plus the 48k competition rows, about 80k after dropping ties, multi-turn conversations and duplicates. The teachers see the **model names** before each response. A teacher that knows which chatbots are fighting produces sharper soft labels than the blind student could.

**Stage 3, distillation.** Out-of-fold teacher predictions become soft labels. First, the team **manually reviewed rows where teachers disagreed most with the human label and corrected the mislabels**. Then they soft-labelled about 230k more rows, among them PPE-Human-Preference-V1 (16k, included because they suspected it correlated with the leaderboard "fearing others would"), nbroad's sets (25k) and their own 50k synthetic set.

That synthetic set is where multilinguality enters. Prompts from lmsys-chat-1m, filtered to Arena-Hard complexity 3 or higher, half non-English, matched to eight MT-Bench categories, answered by Llama-3.1-405B-Instruct-FP8, Llama-3.3-70B, Qwen2.5-72B and Athene-V2-Chat under vLLM. The loss is a weighted sum of cross-entropy on the hard label, KL to the soft label, and a cosine term. The final model linearly merges a full-data model with one trained without the last two datasets.

**Inference.** tascj's padding-free sequence packing, ported to Qwen2.5, spends no compute on pad tokens. Pass 1 runs the merged model on every row. Pass 2 runs the full-data model on the A/B-swapped input for the 33% of rows where pass 1 was least certain. Here is that gate as an illustrative toy, not the team's code (theirs is linked in Sources):

```python
# Illustrative toy of uncertainty-gated swap TTA. Not any team's actual code.
import numpy as np
import torch

def score(model, tok, prompts, a_list, b_list, max_len=3072):
    """Return p(A wins) for each row with a 2-class sequence classifier."""
    out = []
    for p, a, b in zip(prompts, a_list, b_list):
        text = f"<prompt>{p}</prompt><response_a>{a}</response_a><response_b>{b}</response_b>"
        enc = tok(text, truncation=True, max_length=max_len, return_tensors="pt").to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits[0].float()
        out.append(torch.softmax(logits, dim=-1)[0].item())
    return np.array(out)

def two_pass(model_main, model_swap, tok, prompts, a_list, b_list, frac=0.33):
    p1 = score(model_main, tok, prompts, a_list, b_list)
    margin = np.abs(p1 - 0.5)                 # small margin = unsure
    k = int(len(p1) * frac)
    unsure = np.argsort(margin)[:k]           # the 33% closest to 0.5
    # Swap A and B, so the model's "A wins" now means the original B won.
    p_swap = score(model_swap, tok,
                   [prompts[i] for i in unsure],
                   [b_list[i] for i in unsure],
                   [a_list[i] for i in unsure])
    p_final = p1.copy()
    p_final[unsure] = 0.5 * p1[unsure] + 0.5 * (1.0 - p_swap)
    return np.where(p_final >= 0.5, "model_a", "model_b")
```

Real solutions also sort by length, split rows across both GPUs and pack sequences; the gate is the part worth copying.

What did not work for them: a GPT-4o critique model meant to add chain-of-thought signal (soft labels with critiques came out worse every time), layer pruning gemma-2-27b or Qwen2.5-14B (no better than plain gemma-2-9b), and forced order-invariant embeddings.

## 2nd and 3rd place in depth

### 2nd: zhudong1949, the multilingual curriculum

The solo second place missed first by 0.000045 by a different route. He started from **tascj's LMSYS-trained gemma2-9b and ArmoRM-Llama3-8B checkpoints**, swapped their three-class heads for two-class ones, and kept tascj's full fine-tuning framework with proportional middle truncation.

His first submission soft-labelled nbroad's v1 and v2 open-model sets (21k; v3 was too close in quality to label reliably) and ensembled gemma on the normal order with llama on the swapped order at 3.3:1: 0.709 public, 0.708 private.

The winning submission added 74k pairs he generated. He split deduplicated lmsys-chat-1m prompts into English (424k) and other languages (103k), then sampled three batches that leaned further away from English each time.

![Second place's three generated batches to scale: non-English share 70%, 78%, 95%, then English-first, multilingual-last epochs](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-10.webp)

The bars above are the batches: 7k non-English plus 3k English, then 21k plus 6k, then 36k plus 2k, a non-English share of 70%, 78% and 95%. He answered every prompt with 13 models under vLLM, from Llama-3.2-1B up to Qwen2.5-72B and Llama-3.3-70B, including DeepSeek-R1-Distill-Qwen with think sections removed. That spread of model sizes is deliberate: a battle between a 1B and a 72B answer teaches "obvious winner", a battle between two 70B answers teaches the subtle cases. He pseudo-labelled with his submission-1 pair (gemma on the normal order, llama on the swapped order, 3.3:1) and dropped rows whose two probabilities were within 0.03, the pairs his own judge could not separate.

Then a curriculum. He re-pretrained the LMSYS checkpoints on the 95k pseudo-labelled rows (starting again from the LMSYS weights "to avoid pseudo-label noise", rather than continuing from submission 1), then fine-tuned on the full WSDM data for two epochs: **epoch 1 on an English subset (90% of the English rows), epoch 2 on a multilingual subset (the other 10% of English plus every other language)**. The last thing the model saw was the multilingual mix, which is the test's mix. At inference llama re-scores only rows where $|p_a - p_b| \lt 0.8$, combined 2.5:1. Public 0.709, private 0.716: the public board could not tell his two submissions apart, and the future test could.

Why it worked here: he never trained a 72B teacher, yet he got the teacher's effect by inheriting LMSYS-trained judges and feeding them data shaped like the new test. What it bought, by his own numbers: 0.008 private between submission 1 and submission 2, whose main changes are the 74k generated multilingual pairs, the re-pretraining and the curriculum. Dropped along the way: Qwen2.5-72B distillation (only one fine-tuning cycle fitted his GPUs), Skywork reward models as labellers or backbones, Skywork 80K data, Bradley-Terry loss and multi-loss weighting.

### 3rd: PLaMo 1000000B, the causal-LM reformulation

Third place made the most consequential engineering choice of the competition. Instead of a classification head he trained a **causal language model** and read the logits of exactly two tokens, "A" and "B", borrowing the pattern from Eedi's first-place reranker. The point was serving: a causal LM runs under vLLM with paged attention, continuous batching and prefix caching, which a custom classification head does not get for free (the [vLLM deep dive](/blog/machine-learning/inference-frameworks/vllm-deep-dive) covers those).

![An A/B-token causal LM: of the whole vocabulary's logits at the last position, only A and B are read and softmaxed into p(A)](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-11.webp)

The picture above is the whole trick, and four of the nine writeups (3rd, 4th, 5th, and 7th's Gemma members) used it. The model is asked a question in plain language and answers with one token. Of the roughly 150k logits at the last position, only two matter; a softmax over just those two is $p(A)$. Training is ordinary language modelling restricted to that one position: his custom `SFTTrainer.compute_loss` takes the A and B logits and applies cross-entropy (or a distillation loss) to them alone.

The template asks which response is best, answer with the letter only, and includes a `<Language>` field filled by fastText language ID. Prompt, A and B are each capped at 2,048 tokens, so the input tops out near 6,144. The final pair was Qwen2.5-14B-Instruct, post-pretrained on UltraFeedback-binarized plus data collected by tascj's LMSYS team, and Phi-4 without post-pretraining, each trained on the LMSYS 55k and 33k sets plus WSDM.

![Third place's fold-0 CV: the 1.4e-4 learning-rate collapse to 0.508, and distillation lifting Qwen2.5-14B to 0.7135 and 0.7169](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-12.webp)

His CV table, drawn above, holds two lessons. First, the learning-rate cliff is sharp: Qwen2.5-14B at 1e-4 scored 0.7051 on fold 0, and at 1.4e-4 the loss spiked and accuracy collapsed to 0.508, a coin flip. Second, the distillation gain is about labels, not teacher size. Distillation from Qwen2.5-72B and Athene-V2-Chat at temperature 5 with soft-loss weight 0.9 reached 0.7135, more teachers 0.7169. Then the surprise: **self-distillation from the 14B's own logits matched 72B distillation**. In his words, "maybe it is the effect of label cleaning brought by soft logit that really matters." KL alone was enough; adding a cosine term gave no clear gain.

![Third place's clock over length-sorted rows: Qwen2.5-14B on all, swap pass on 25%, Phi-4 on the shortest 60% with length-based weights](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-13.webp)

He quantised with auto-round (sequence length 6,144, 512 calibration samples, 3,000 iterations) and planned the clock like a scheduler, as the lanes above show. Rows are sorted by length. Qwen-14B scores everything; a swap pass covers 25% of rows, helped by vLLM's prefix cache (about 70k to 74k tokens per minute on the two T4s). The rest of the 265 or 690 minutes goes to Phi-4, which got through about 60% of the rows in the training phase, shortest first. Its ensemble weight follows the prompt-length quantile: 0.5 up to the median, 0.15 from the median to the third quartile, and a planned 0.1 above that which never ran, because Phi-4 never reached those rows. His LB probes showed Phi-4 good on short prompts and bad on long ones, so the clock and the weighting agree.

Why it worked here: the reformulation turned a serving problem into one vLLM already solves, and the freed time bought a second model and a swap pass. What it bought: 0.714967, third, as a solo entrant without a 72B model at test time. He chose his final submission by leaderboard score, and because that score was unstable he trained the same model with different seeds and linearly merged the weights, a robustness choice for a test nobody could see. He gave up one idea: a Qwen2.5-3B model writing a chain of thought about the user's task, worth +0.001 to 0.002 but timing out.

## 4th to 7th place in depth

### 4th: HKUST-GZ DSA KiMi Lab, a loss for each stage

**What.** HengweiDAI, solo, 0.714067, built on sayoulala's LMSYS pipeline and an A/B-token causal LM. The judge prompt lists the input tags, asks to "Return only one letter: A or B", and ends in `' Choice: '`; the score is the A logit against the B logit at that position.

![Fourth place's whole-vocabulary loss then A-versus-B loss, and five folds all rising from epoch 1 to epoch 2](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-14.webp)

**How.** The figure above shows his distinctive idea, a different loss per stage. Post-pretraining on UltraFeedback and `C4AI-Community/multilingual-reward-bench` used cross-entropy of the answer token **against the whole vocabulary**, with AB and BA orders in the same batch at 1,024 tokens. Fine-tuning on LMSYS (ties removed) plus WSDM used cross-entropy **between the A and B logits only**, AB order, 2,048 tokens. He reports the wide loss "can raise the upper limit" but needs more steps. Three teachers, Athene-V2-Chat, Llama-3.1-Nemotron-70B and Qwen2.5-72B, trained the same way, produced soft labels for a 14B student, and a second epoch lifted every fold: from 0.7184, 0.7108, 0.7134, 0.7044 and 0.7085 to 0.7209, 0.7153, 0.7145, 0.7091 and 0.7115, gains of 0.0011 to 0.0047. Training ran on 40 A100 80GB cards from his lab. At inference, vLLM with tensor parallelism 2 generates one token with `allowed_token_ids` set to the two letters plus `logprobs`, because a plain top-N request can miss both letters.

**Why it worked and what it bought.** The quantisation choice is the lesson: fp16 CV 0.714, GPTQ 8-bit CV 0.713, AWQ 4-bit CV 0.710. AWQ won the public board (0.708 against 0.703); he shipped GPTQ on CV, and private agreed (0.714 against 0.709). That decision alone is worth half a point of accuracy, more than separates 4th from 9th. A ranking model, a fourth teacher (Llama-3.3-70B, under 0.0005 difference) and dropping the 5 to 10% of rows where six 70B models disagreed most with the label all changed nothing.

### 5th: Just doing, the plain recipe done carefully

**What.** Five members, 0.712627, three posts. Qwen2.5-14B-Instruct as a causal LM, following the Eedi first-place pattern, beat a Gemma-2 model and DeepSeek-R1-Distill-Qwen-14B (+0.001 CV but -0.003 LB; they suspect a one-token answer wastes a reasoning model).

![Fifth place's public LB ladder to scale, from zero-shot 0.6254 to 0.706812, middle truncation the largest step](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-15.webp)

**How.** The prompt lists eight judging criteria (completeness, accuracy, clarity, concision, examples, tone, reasoning, format) and ends "Which response is more likely to be selected by a user? (A or B)", with the query and both responses truncated from the middle. Data: WSDM 48k plus LMSYS 55k and 33k plus nbroad's open-model sets, deduplicated and doubled by swapping, about 2 x 120k rows. Stage 1 trains a **LoRA r=64, alpha 128** with hard labels, separate learning rates of 1e-5 for the LoRA A matrices and 5e-5 for B, batch 16, 4,096 tokens, one epoch, about 12 hours on six A100s. Stage 2 smooths labels to 0.05 and 0.95, adds the open-model sets with stage-1 soft labels, and takes about 16 hours. Inference: vLLM in fp16 with CPU offload to fit 8,192 tokens on a T4, one generated token, A logit against B logit.

**What it bought.** Their ladder, drawn above, is the best ablation published in this competition. Middle truncation alone was worth +0.068 over zero-shot, more than every later step combined. Swap added +0.0074, extra data +0.0026 and the open-model soft labels +0.0029. The tie-break rule (prefer the response with more numbers when the logits nearly tie) added 0.0001. Left truncation (0.6907), random few-shot (0.6910) and DPO plus BCE (0.689) all scored below the step they would have replaced. **Why it worked here:** no 70B teacher, no custom engine, no distillation, and they finished 0.0035 behind the winner, under 90 rows on a 25,000-row test. The gap between a careful plain recipe and the best possible one was this small.

### 6th: Oh Your Mercy Never Fails, pseudo-labels at scale

**What.** Five members, 0.712582. The core was data volume: about **560k** pseudo-labelled pairs after removing short responses.

![Sixth place's 560k pseudo-labelled pool drawn about twelve times the 48k competition rows](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-16.webp)

**How.** The pool, drawn to scale above, came from three places: the LMSYS 3rd-place team's generated data, lmsys-chat-1m prompts answered through commercial APIs, and about ten open DPO datasets such as RLHFlow. A fine-tuned Gemma-2-9B labelled all of it; fine-tuned Llama-3.3-70B and Qwen2.5-72B labellers were slightly better but far slower. Separately, those two 70B-class teachers were distilled with KL, cross-entropy or their equal average. The final models were LoRAs trained directly on **4-bit** Qwen2.5-14B and Gemma-2-9B at 2,500 tokens (3,072 gave nothing). Qwen scores every row; Gemma is consulted where Qwen was unsure, filling the 12-hour budget.

**Why it worked and what it bought.** Pseudo-labels alone, with no competition data at all, scored above 0.693 public, so the cheap labeller transferred most of what the competition data teaches. The DPO sets' own labels were useless for training, but their prompts and responses were good raw material once relabelled by a model that had learned Arena taste. Distillation helped Gemma measurably and Qwen not at all. Their "did not work" list is the longest here (see the table below).

### 7th: Team Turing, the cascade

**What.** Trushant Kalyanpur and Raja Biswas, 0.712222, built in a three-week sprint. Their inference is a cascade where each larger model sees fewer rows.

![Seventh place's cascade: gemma-2-9b on every row, Qwen2.5-14B on the next 35%, a 32B or 24B model on the top 15%](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-17.webp)

**How.** Gemma-2-9b (fp16, 4,096 tokens) scores every row in 6.5 minutes per 512 rows; uncertainty is ${1 - |p - 0.5|}$. The next 35% most uncertain rows go to Qwen2.5-14B (fp16, 3,072 tokens, 10.5 minutes per 512) at weight 1.0; the top 15% go to Qwen2.5-32B GPTQ (20 minutes per 512) in one submission or Mistral-Small-24B GPTQ (16.4 minutes) in the other, at weight 1.5, both at 2,048 tokens. Gemma members read A/B token logits trained with a combined language-model and reward-modelling loss ([arXiv 2406.10216](https://arxiv.org/abs/2406.10216)); the others used a plain linear classification head, kept simple for generalisation. Besides WSDM, LMSYS and PPE labels, they pseudo-labelled about 60k open pairs and **100k pairs they generated from WildChat-1M and lmsys-chat-1m prompts, cluster-sampled to match the Arena Explorer topic mix**, using fine-tuned Qwen2.5-72B and Llama-3.1-Nemotron-70B.

**Why it worked and what it bought.** The timings make the economics plain: a 32B pass costs about three times a 9B pass per row, so it can only be afforded on a slice, and the slice it can change is the uncertain one. Designed for an unseen test, it finished seventh after three weeks.

### Ranks 8 to 10: no writeup

**sayoulala (8th)** won LMSYS and reopened that code mid-competition "for fairness"; 4th built on it. **quenn (9th)** published nothing we could find. **tascj (10th)** placed second in LMSYS; his code and checkpoints started both 1st and 2nd here. The two people whose work shaped the top of this board finished 8th and 10th on it, and neither wrote up what they changed.

## Beyond the top 10: the other two writeups

Both remaining writeups are lean single-model recipes.

- **12th, monsaraida, 0.710872.** One Qwen2.5-14B-Instruct, **QLoRA rank 8**, learning rate 2e-4, one epoch, 2,048 tokens, two stages (UltraFeedback and DPO pretraining, then Arena data). Middle truncation inserts a literal `(snip 123 chars)` marker carrying the number of characters cut, which improved accuracy; an auxiliary head predicts the model names at loss weight 0.1, using training-only columns as free signal; swapped pairs helped only in the same batch, and a swapped second pass covered the 40% of rows closest to 0.5.
- **34th, nkcs, 0.705157.** Gemma-2-9b-it with QLoRA (learning rate 2e-4, 3,074 tokens) in five stages: train on the LMSYS sets, then WSDM, pseudo-label nbroad's set and `orpo-dpo-mix-40k`, retrain on those with soft labels ("hard labels did not yield satisfactory results"), and finish on WSDM. Inference uses length-based dynamic batching and swap TTA only where the two probabilities differ by less than 0.25.

![Where the second pass went: horizontal bars for 1st, 3rd, 7th, 12th and 2nd place, each full width for the base model with an overlaid segment showing the share of rows that got extra compute, from 15% to 60%](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-7.webp)

The bars above line up the uncertainty gates across the board: one cheap pass on everything, an expensive pass only where it can change the answer.

## What the forum taught everyone

The most influential thread was sayoulala reopening his LMSYS winning code (93 votes): from week one, the LMSYS winners' recipes were everyone's baseline. Nicholas Broad posted three multilingual open-model response sets; 1st and 2nd used them. CV-versus-LB threads argued over trusting a noisy board, and a GPU survey made the compute gap explicit. No leak was reported.

![Self-reported public scores against private scores for five submissions: 2nd place's two submissions start level and split, 4th place's AWQ and GPTQ lines cross, and 5th place rises](/imgs/blogs/kaggle-wsdm-cup-multilingual-arena-solutions-8.webp)

**The shake-up, from the teams' own numbers.** With API public scores wiped, the chart above uses only scores teams wrote down. Private ran 0.006 to 0.011 above public for the three submissions these teams chose, which suggests the forecasting set was easier or differently distributed. And the public board mis-ranked at least two decisions. Second place's two submissions tied at 0.709 public and split to 0.708 and 0.716 private. Fourth place's quantisation choice is cleaner still: AWQ 4-bit scored 0.708 public and 0.709 private; GPTQ 8-bit scored 0.703 public and 0.714 private. He picked GPTQ because its CV (0.713 against 0.710) said so, despite a 0.005 public deficit. For why the two methods diverge, see [weight-only quantization with GPTQ and AWQ](/blog/machine-learning/edge-ai/llm-quantization-weight-only-gptq-awq).

## What did not work

Aggregated from all nine published writeups:

| Tried | Result | Reported by |
|---|---|---|
| Chain of thought or critiques | Worse, or gains lost to timeouts | 1st, 3rd, 6th; 5th did not ship its +0.003 |
| A 72B judge in the notebook | Only 5% of rows fit | 1st |
| Layer pruning; order-invariant embeddings | No gain | 1st |
| Skywork reward models and data; Bradley-Terry loss | No gain | 2nd |
| Learning rate 1.4e-4 on Qwen2.5-14B | Collapse to 0.508 | 3rd |
| Fourth teacher; dropping high-disagreement rows; AWQ 4-bit | No change; worse private | 4th |
| Few-shot; DPO plus BCE; 8,192-token training; 2 epochs | LB down | 5th |
| DeepSeek-R1-Distill-Qwen-14B as the judge | Worse on LB | 5th, 12th |
| LoRA merge; swap TTA; GPT-3.5 labellers; mDeBERTa | Degraded or no effect | 6th |
| Language-ID auxiliary head | No gain | 12th |

Two patterns run through this table. Reasoning did not help a one-token judge: four teams tried chain of thought and none shipped it. And the 72B model was always the best teacher but never a usable judge inside the notebook.

## Lessons that transfer

**1. A sequel starts from the previous winners' open code.** 1st, 2nd and 4th all built on LMSYS 1st or 2nd place code and weights. Spend week one reproducing them on the new data.

**2. Soft labels clean labels.** Third place's self-distillation matched 72B distillation, and first place hand-fixed teacher-human disagreements. With crowd votes as labels, a teacher's probability is often closer to the truth than the vote; [knowledge distillation fundamentals](/blog/machine-learning/edge-ai/knowledge-distillation-fundamentals) explains why soft targets carry more signal.

**3. Synthesise data to match the test, on purpose.** 1st matched language share, difficulty and MT-Bench categories; 7th cluster-sampled to the Arena topic mix; 2nd tilted batches toward non-English and trained English before multilingual.

**4. Spend extra compute only where the decision is close.** Seven of nine published solutions gated a second pass on uncertainty.

**5. Reformulate for your serving stack.** A causal LM emitting one of two tokens gets vLLM's batching and prefix cache. Three of the top five went that way.

**6. When the test comes from the future, pick by CV.** Fourth place's GPTQ choice and 2nd's tied submissions both show the public board ranking decisions wrongly.

### If you enter a competition like this

- Reproduce the previous competition's top two public solutions in week one.
- Write the inference budget as tokens per minute on the target hardware, then count affordable passes.
- Truncate from the middle, sort by length, keep both A/B orders in the same batch.
- Train a teacher with everything the test lacks (model names included); distil it into the largest student the notebook runs.
- Read the rows where teacher and human disagree most; some are wrong labels.
- Gate every second pass on the margin around 0.5, and choose the final submission by CV.

## References

**Competition**

- [WSDM Cup: Multilingual Chatbot Arena, competition overview](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena)
- [Writeups tab](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/writeups) and [forum](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion): 9 writeups found, all listed below

**Writeups by rank**

- 1st, whitefebruary: [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/569902)
- 2nd, zhudong1949: [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567948)
- 3rd, PLaMo 1000000B: [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567584)
- 4th, HKUST-GZ DSA KiMi Lab: [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/568522)
- 5th, Just doing: [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567856), [part 2](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567724), [part 3](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567617)
- 6th, Oh Your Mercy Never Fails: [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567600)
- 7th, Team Turing: [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567589)
- 8th to 11th, sayoulala, quenn, tascj, Evalthon: no writeup
- 12th, monsaraida: [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567614)
- 34th, nkcs: [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/568535)

**Code**

- 1st, whitefebruary: [maxreciprocate/kaggle-lmarena-1st-place](https://github.com/maxreciprocate/kaggle-lmarena-1st-place), [synthetic 50k set](https://huggingface.co/datasets/reciprocate/kaggle-lmarena-synth-50k)
- 2nd, zhudong1949: [zhudongwork/wsdm-cub-2nd-place-solution](https://github.com/zhudongwork/wsdm-cub-2nd-place-solution)
- 3rd, PLaMo 1000000B: [LIHANG-HONG/WSDM-Cup-3rd-place-solution](https://github.com/LIHANG-HONG/WSDM-Cup-3rd-place-solution)
- 4th, HKUST-GZ DSA KiMi Lab: [inference notebook](https://www.kaggle.com/code/daihengwei/wsdm-vllm-gen-inference-pb714)
- 5th, Just doing: [lcy80366872/kaggle-project (wsdm)](https://github.com/lcy80366872/kaggle-project/tree/main/wsdm), [inference notebook](https://www.kaggle.com/code/linchenyu/5th-place-solution)
- 7th, Team Turing: [inference notebook](https://www.kaggle.com/code/conjuring92/wsdm-7th-place-solution)
- sayoulala: [reopened LMSYS winning code](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/554766)

**Papers and other sources**

- lhwcv: [CV vs LB thread](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/552368)
- Nicholas Broad: open-model multilingual sets [part 1](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/552166), [part 2](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/556059), [part 3](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/557746)
- [Leaderboard manipulation concern](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/551090)
- [GPU survey](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/561080)
- [Regularizing Hidden States Enables Learning Generalizable Reward Model for LLMs](https://arxiv.org/abs/2406.10216), the loss 7th place used for its Gemma members
