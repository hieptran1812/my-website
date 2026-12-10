---
title: "AIMO Progress Prize 1: how Numina won with tool-integrated reasoning on two T4s"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "All 12 solution writeups from Kaggle's first AI Mathematical Olympiad prize, dissected with the teams' own code, reports and ablations: Numina's 860k plus 72k training data and SC-TIR loop line by line, CMU's weight-interpolated reward model and geometric-mean vote, after exams' scoring rule and bf16 vLLM patch, codeinter's dual-GPU sampler and TimeManager, and the public baseline everyone forked."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "math-reasoning", "tool-integrated-reasoning", "self-consistency", "test-time-compute", "reward-model", "deepseekmath", "vllm", "gptq"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 58
---

> **TL;DR.** Kaggle's first AI Mathematical Olympiad Progress Prize (April to June 2024, 1,161 teams, a prize fund of USD 1,048,576) asked an offline notebook on two T4 GPUs to answer 50 new olympiad-style problems in nine hours, each answer an integer from 0 to 999. Team **Numina** won with 29 of 50 by fine-tuning DeepSeekMath-7B-Base in two stages, ending on tool-integrated reasoning traces, and then sampling 48 copies of each problem that write Python, execute it, read the output and vote. Every one of the four top-20 teams that published a writeup used the same backbone family, the same Python-in-the-loop and the same vote; the two that fine-tuned took first and second. **The lesson:** test-time compute was the price of entry. Training data was the difference.

![The lever strip: AIMO Progress Prize 1 was decided on test-time compute, with training data separating first place from the pack](/imgs/blogs/kaggle-aimo-progress-prize-1-solutions-1.webp)

The strip above is the mental model for this series, set up in [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work): five levers, one lit per competition. AIMO 1 is where the series turns from retrieval (the [LLM Science Exam](/blog/machine-learning/learn-from-kaggle/kaggle-llm-science-exam-solutions) story) to test-time compute. It also has an unusual shape for a top-20 synthesis: **only four of the top 20 teams published a writeup.** Ranks 6 to 20 published nothing, and rank 5 explained in a forum comment that its submission was an unmodified fork of a public notebook. So this post goes deep on ranks 1 to 4, says plainly what is unknown about the other sixteen, and treats the rank-5 fork as the competition's most useful control experiment.

## The task in 60 seconds

The host released 110 new problems written by an international team, pitched "a bit easier than AIME, between AIME and AMC 12". They were text only, in LaTeX, and every answer was a non-negative integer reported modulo 1000. Ten problems were public training examples, 50 formed the public leaderboard and 50 the private one, with no overlap. During the competition your notebook only ever saw the public 50; the private 50 were served once, at the final rerun. Problems arrived **one at a time, in random order**, through a Python evaluation API, so you could not look ahead, sort by difficulty or batch them.

![The notebook budget: two T4s or one P100, nine hours cut into 50 slices of 10.8 minutes, uneven real costs (illustrative), and a queue that shows only the current problem](/imgs/blogs/kaggle-aimo-progress-prize-1-solutions-2.webp)

The budget card above is the whole constraint. Two T4s (or one P100), nine hours per rerun with up to 30 minutes of deliberate runtime obfuscation, no internet, and open pre-trained models allowed. Nine hours over 50 problems is 540 minutes divided by 50, or **10.8 minutes per problem on average**, and that average hides the problem: you do not know in advance which problems are cheap. Teams got two submissions a day. Places 1 to 5 paid USD 131,072, 65,536, 32,768, 16,384 and 8,192. An Overall Progress Prize of at least USD 794,624 waited for the first team to reach 47 of 50 on both sets; nobody came close, and it rolled over. An Early Sharing Prize of USD 10,000 went to the first public notebook to reach 20 of 50 before 22 April 2024; the community credits Abdur Rafae's "Improved Code Interpretation" notebook with it, and that notebook matters more than any other artifact in this post.

The data is not ours to reproduce, so here is an illustrative problem in the same style and the kind of trace every top team wanted its model to write.

![An illustrative problem in the competition's style and a tool-integrated reasoning trace: a sentence of reasoning, a Python block, the executed output, and the boxed answer](/imgs/blogs/kaggle-aimo-progress-prize-1-solutions-3.webp)

Notice the four parts: a sentence of plan, a short program, the interpreter's output pasted back into the context, and a `\boxed{}` answer. This is **tool-integrated reasoning** (TIR): the model reasons, Python counts. Almost every idea in this competition is about getting more traces of this shape, getting better ones, or choosing among them.

## The metric: correct answers out of 50

The score is plain exact-match accuracy, shown as a count:

$$
\text{score} = \sum_{i=1}^{50} \mathbf{1}\left[\hat{a}_i = a_i\right], \qquad \hat{a}_i, a_i \in \{0, 1, \dots, 999\}
$$

where $a_i$ is the true answer to problem $i$ and $\hat{a}_i$ is the integer your notebook returned. There is no partial credit and no probability; a wrong integer and a crash both score zero. The host's reference point was Gemma 7B at 3 of 50.

![Accuracy on the 50 private problems as filled cells: the host's Gemma 7B baseline solved 3, rank 20 solved 18, an unmodified public notebook fork 20, CMU_MATH 22 and Numina 29, far short of the 47 needed for the grand prize](/imgs/blogs/kaggle-aimo-progress-prize-1-solutions-4.webp)

Read the cells as a worked score: Numina's 29 is 29 right and 21 wrong. The striking row is rank 5, an **unmodified fork of a public notebook** at 20, only two below second place. A metric this coarse, on 50 items, has a large noise floor. One problem is two percentage points, and the fourth-place writeup reports that the random seed alone moved its public score by about 3 problems. Eight teams tied at 20 and seven at 19, and Kaggle breaks ties by earlier submission, so ranks 5 to 12 are not a skill ordering.

## What made it hard

Three things, and the third is the one that decided the winner.

**Old, small GPUs.** The T4 has no bf16, no FlashAttention-2 and no working `torch.compile` path, so every speed trick of mid-2024 was off the table. Numina found that static KV cache plus `torch.compile` gave 2 to 3 times faster generation on an H100 and broke on the T4. It also fixed the model: [DeepSeekMath-7B](/blog/machine-learning/frontier-models/deepseekmath-data-pipeline-and-grpo-origin) was the strongest open math model that fit. Numina tried InternLM-20B, CodeLlama-33B and Mixtral-8x7B and dropped them as slow, with "mysterious timeouts".

**Random order and a fixed clock.** You cannot budget by difficulty in advance. Spend too long on an early hard problem and the easy ones at the end starve; stop early and you lose problems you could have solved. The top teams disagreed on what to do about it.

**A 50-problem leaderboard you cannot trust.** With seed variance near 3 problems, a public improvement of 2 is indistinguishable from luck. Numina's writeup puts it bluntly, "good validation sets are all you need", and the team that took this most seriously won by seven problems.

## The top-20 scorecard

Public scores were wiped from the Kaggle API after the competition finalized (every team shows 0), so **public rank is unavailable for every team**, and the column is blank on purpose. Scores are private, out of 50.

| Rank | Team | Private | Public-rank move | Key idea | Source |
|---|---|---|---|---|---|
| 1 | Numina | 29 | unavailable | Two-stage full SFT of DeepSeekMath-7B-Base (CoT, then ToRA-style TIR), 8-bit GPTQ, SC-TIR with N=48, M=4 | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/numina-numina-1st-place-solution) |
| 2 | CMU_MATH | 22 | unavailable | Fine-tuned DeepSeekMath-7B-RL policy plus a 7B outcome reward model, geometric-mean weighted vote | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/cmu-math-2nd-place-solution-all-code-and-datasets-) |
| 3 | after exams | 21 | unavailable | No fine-tuning; DeepSeekMath-7B-RL in vLLM, 120 to 160 samples, penalty on small numbers and numbers from the statement | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/after-exams-3rd-place-solution) |
| 4 | codeinter | 21 | unavailable | One model copy per T4, adaptive TimeManager, 3 attempts for `[asy]` geometry, small-integer down-weighting | [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/codeinter-4th-place-solution) |
| 5 | Conor #2 | 20 | unavailable | Unmodified fork of the Early Sharing Prize notebook; prize declined | [comment](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/523125) |
| 6 | TheEighthDay | 20 | unavailable | unknown | no writeup |
| 7 | [Deleted account] | 20 | unavailable | unknown (account deleted) | no writeup |
| 8 | Vaishnavi Mudaliar | 20 | unavailable | unknown | no writeup |
| 9 | kaiwu | 20 | unavailable | unknown | no writeup |
| 10 | curiousgeorge | 20 | unavailable | unknown | no writeup |
| 11 | Hoang Tu Anh | 20 | unavailable | unknown | no writeup |
| 12 | Quickpanda | 20 | unavailable | unknown | no writeup |
| 13 | zby | 19 | unavailable | unknown | no writeup |
| 14 | aigood | 19 | unavailable | unknown | no writeup |
| 15 | ZhujunXu | 19 | unavailable | unknown | no writeup |
| 16 | BU123 | 19 | unavailable | unknown | no writeup |
| 17 | Practice makes perfect (Abdur Rafae) | 19 | unavailable | Author of the baseline notebook; final configuration undocumented | no writeup |
| 18 | rl12 | 19 | unavailable | unknown | no writeup |
| 19 | Dileep Jayamal | 19 | unavailable | unknown | no writeup |
| 20 | aha | 18 | unavailable | unknown | no writeup |

The 18-point tie continues past the cut to ranks 21 and 22. The sweep behind this table paged all 388 discussion topics by title and by every top-22 member's username, and cross-checked the leaderboard's writeup links. **12 writeups found, all covered**: ranks 1 to 4 in depth below, and eight more from 36th place down to 755th, each summarised in [the long tail](#the-long-tail-eight-writeups-below-the-top-20). Rank 5 left a forum comment, not a writeup.

## The top-20 landscape

Sixteen of the top 20 published nothing, so any "N of 20" statistic would be invented. The honest denominator is **4 teams with writeups**, plus what rank 5 told us in a comment. The matrix below draws ranks 6 to 20 anyway, as grey unknowns, because the absence is itself a finding: in this competition, the leaderboard tells you what scored and almost nothing about why.

![Technique matrix for the top 20: rows are techniques, columns are private ranks 1 to 20; ranks 1 to 4 have writeups, rank 5 explained itself in a comment, and ranks 6 to 20 are all unknown](/imgs/blogs/kaggle-aimo-progress-prize-1-solutions-5.webp)

Counting from the cells, with the four writeups as the denominator: 4 of 4 used a DeepSeekMath-7B backbone, Python in the loop and a vote; 3 of 4 built on Abdur Rafae's notebook, kept an offline validation set, down-weighted 0 or small answers and ran vLLM; 2 of 4 fine-tuned, both on GPT-4 generated solutions; 1 of 4 each used a learned reward model (CMU_MATH), 8-bit quantisation (Numina), a statement-number penalty (after exams) and an adaptive time budget (codeinter).

**Table stakes.** DeepSeekMath-7B, Python in the loop, many samples, vote. Every documented entry did all four, and rank 5 is direct evidence of how far that alone goes: the public baseline, unchanged, landed at 20.

**What separated the top 2 from everyone else: training.** Only Numina and CMU_MATH fine-tuned, both on solutions generated by GPT-4. Ranks 3 to 5, at 21, 21 and 20, were inference-only on the same baseline. The gap from 20 or 21 to 29 is the clearest evidence in the competition that better reasoning traces in the weights beat cleverer selection at inference time.

**Where the writeups contradict each other.**

- *Time management.* codeinter built an adaptive `TimeManager`; Numina deliberately fixed the width and depth of search because the time-budget tricks it tried gave high variance. Both reached the money.
- *More samples.* codeinter's design maximised samples per problem (21 per GPU on two GPUs, up to 42). after exams reported that more generations had stopped improving validation.
- *vLLM.* The top three used it. Outside the top 20, Geremie Yeo could not get vLLM past 13 and hit the same "mysterious timeouts" Numina described.

## The winning solution: Numina

Numina is an open AI-for-maths initiative founded in late 2023 by Jia Li, Yann Fleureau, Guillaume Lample, Stan Polu and Hélène Evain; for this competition it was joined by Lewis Tunstall and Edward Beeching of Hugging Face. The Kaggle team that took first place lists Jia Li, Edward Beeching, Lewis Tunstall and Hélène Evain. No team in this competition published more. Besides the [Kaggle writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/numina-numina-1st-place-solution), there is a long [Hugging Face blog post](https://huggingface.co/blog/winning-aimo-progress-prize), a [GitHub repository](https://github.com/project-numina/aimo-progress-prize) (Apache-2.0) with the training scripts, configs, quantisation script and the exact submission notebook, a 2024 [technical report on the dataset](https://github.com/project-numina/aimo-progress-prize/blob/main/report/numina_dataset.pdf), both training sets, both models, and the four validation sets. The [Kaggle notebook](https://www.kaggle.com/code/lewtun/numina-1st-place-solution) is code-identical to the one in the repo. A September 2024 [interview with Lewis Tunstall](https://thesequence.substack.com/p/the-sequence-chat-lewis-tunstall) fills in a few gaps. This section is built from all of them, and it corrects two claims from an earlier version of this post (noted where they occur).

![Numina's pipeline: DeepSeekMath-7B-Base, a chain-of-thought SFT stage, a tool-integrated SFT stage on GPT-4 traces, 8-bit GPTQ, SC-TIR with 48 samples and 4 rounds, and a majority vote; the public score climbed from 8 to 16 to 27 (a KTO variant) and 29 as the data changed](/imgs/blogs/kaggle-aimo-progress-prize-1-solutions-6.webp)

The pipeline is short to describe: fine-tune `deepseek-math-7b-base` twice, quantise it to 8 bits, then at inference sample 48 tool-using solutions per problem for up to 4 code rounds and take a majority vote. It was expensive to build, and almost all of that expense is in the data.

### The data: 860k prose solutions, then 72k tool traces

The two-stage recipe comes from [MuMath-Code](https://arxiv.org/abs/2405.07551): first teach the model to reason in natural language, then teach it to reason with a Python interpreter. Each stage got its own dataset, and both were later released as NuminaMath-CoT and NuminaMath-TIR.

![Stage 1 data by source (cn_k12 276,591, synthetic_math 167,895, orca_math 153,334, olympiads 150,581 and smaller sets, 859,608 in all) and the Stage 2 funnel from about 100k numeric-answer problems through GPT-4o ToRA traces filtered by answer over 3 passes to 72,441 kept traces](/imgs/blogs/kaggle-aimo-progress-prize-1-solutions-13.webp)

**Stage 1, NuminaMath-CoT.** The [dataset card](https://huggingface.co/datasets/AI-MO/NuminaMath-CoT) lists 859,608 problem and solution pairs. The biggest slices are Chinese K-12 exam problems (276,591), synthetic MATH-style problems (167,895), Orca-Math (153,334) and world olympiad problems (150,581); the competition-grade core that most resembles the test, `amc_aime`, is only 4,072 rows. The report says about 400k of the 860k are competition level. The pipeline behind it is mostly document engineering: PDFs of national and olympiad exams went through Mathpix OCR, were segmented into problem and solution pairs by regex or by hand, and then GPT-4o was used three times over each pair: translate to English, rewrite the official solution as step-by-step chain of thought, and box the final answer. AMC and AIME problems came from the Art of Problem Solving wiki: about 6,500 problems shrank to about 4,300 after decontamination.

**Decontamination** was done twice: remove every 10-gram exact match against the evaluation sets (the DeepSeekMath recipe), then embed every problem with a Mistral embedding model and remove anything within cosine distance 0.15 of a test problem, a threshold the report says was set empirically. The protected targets were MATH, GSM8K, AIME 2024 and AMC 12 2023. AIME 1983 to 2021 stayed in training, AIME 2022 to 2024 were held out for validation (Jia Li, in the Kaggle thread).

**Stage 2, NuminaMath-TIR.** Per section 3.3 of the report, the team extracted roughly 100k problems from the CoT set whose answer is a value, asked GPT-4o (the blog says GPT-4) to solve each one in the [ToRA](https://arxiv.org/abs/2309.17452) format (a rationale, a Python block, the executed output, more rationale) at temperature 0.8, kept only the traces whose final answer matched the reference (exact match for integers, GPT-4o as a judge for other expressions), and re-sampled the failures, three passes in all. What survived is 72,441 traces, which the README calls "approximately 70k" and the July blog "approximately 60,000". The earlier version of this post used the blog's 60k; the released set is 72k.

**Why it worked here.** The private test is AMC-to-AIME level with integer answers, and a 7B model has to learn two separate things to score on it: enough competition mathematics to plan a solution, and the habit of handing every computation to Python and reading the result. Stage 1 supplies the first at scale (the CoT set is about twelve times larger than the TIR set). Stage 2 supplies the second, and because each trace was filtered by its answer, every example the model sees ends in a correct number. Rejection sampling from a strong teacher is what makes the TIR set clean without any human labelling.

**Assessment.** This is the part of the solution that no other team matched, and it is not cheap. CMU_MATH's blog post estimates that generating data of this size cost Numina more than USD 100,000, against about USD 1,000 for CMU's own GPT-4o sampling; that is CMU's estimate, not Numina's. The data also outlived the competition: NuminaMath became one of the standard open math SFT sets. If you want one transferable lesson from first place, it is this: when a strong model is allowed at training time but not at test time, spend the budget on rejection-sampled traces in exactly the format your small model will use at inference.

### Two stages of fine-tuning

Both stages are **full fine-tuning, not LoRA**, with TRL's `SFTTrainer` (packing, gradient checkpointing, bf16, FlashAttention-2) under DeepSpeed ZeRO-3 on one node of 8 H100s. The README says the two stages took about 10 hours in total. The hyperparameters, from the blog table and the repo's [stage 1](https://github.com/project-numina/aimo-progress-prize/blob/main/training/configs/stage-1-cot.yaml) and [stage 2](https://github.com/project-numina/aimo-progress-prize/blob/main/training/configs/stage-2-tir.yaml) configs:

| | Stage 1 (CoT) | Stage 2 (TIR) |
| --- | --- | --- |
| Start from | `deepseek-math-7b-base` | the Stage 1 model |
| Data | NuminaMath-CoT, 859k pairs | NuminaMath-TIR, 72k traces |
| Learning rate | 2e-5, cosine | 2e-5, cosine |
| Global batch | 32 (8 GPUs x 4) | 32 (8 GPUs x 4) |
| Block size | 2,048 | 1,024 |
| Epochs | 3 | 4 |
| Warmup ratio | 0.0 | 0.1 |

The earlier version of this post gave Stage 1 a warmup of 0.1; the blog table, the config (`warmup_ratio: 0.`) and the report all say 0.0. Only the auto-generated block on the CoT model card says 0.1. The shorter Stage 2 block size is a hint about the data: tool traces are short, because the program does the long part.

### What the data bought, measured

The score trajectory on the public board is the most instructive number sequence in the competition, and it needs one correction. A Stage-1-only chain-of-thought model scored **8** of 50 with majority voting over 32 samples. A Stage-2 model trained on MMOS, a dataset where each solution is a single Python program, capped at **16** with maj@32; the blog's explanation is that one program is not enough for a hard problem. Switching Stage 2 to multi-step ToRA traces is what moved the model past that cap: asked in the Kaggle thread how the team jumped from 16 to 27, Jia Li named the format switch. But the **27** on public was the team's **on-policy KTO** variant of the ToRA model, not the plain SFT model, as the earlier version of this post said; and the final submitted SFT model scored **29** on both public and private, per its [model card](https://huggingface.co/AI-MO/NuminaMath-7B-TIR). So the sequence is 8 (prose) to 16 (one program) to 27 and 29 (multi-step tool use), all on the same base and hardware.

The technical report's Table 3 measures the same effect offline, and adds a comparison the leaderboard never gave: Numina's models against the DeepSeekMath-7B-RL model that every inference-only team used.

| Benchmark | Decoding | DeepSeekMath 7B RL | NuminaMath 7B CoT | NuminaMath 7B TIR |
| --- | --- | --- | --- | --- |
| MATH | 0-shot | 51.7% | 55.8% | 68.1% |
| AMC 2023 (of 40) | 0-shot | 9 | 11 | 20 |
| AMC 2023 (of 40) | maj@64 | 14 | 18 | 31 |
| AIME 2024 (of 30) | 0-shot | 1 | 0 | 5 |
| AIME 2024 (of 30) | maj@64 | 1 | 1 | 10 |

Only the TIR column uses tool-integrated reasoning; the other two are prose. The HF blog adds the fairer comparison on MATH, with tools for both: DeepSeekMath-7B-RL with tool-integrated reasoning reaches 58.8%, NuminaMath-7B-TIR 68.2%.

![Grouped bars from the NuminaMath report: on AMC 2023 the TIR model goes from 20 to 31 of 40 with 64 votes while DeepSeekMath RL goes from 9 to 14; on AIME 2024 TIR goes from 5 to 10 of 30 while the others stay at 1](/imgs/blogs/kaggle-aimo-progress-prize-1-solutions-14.webp)

Three readings, in order of importance:

1. **Voting multiplies a good sampler and barely helps a bad one.** On AMC 2023, 64 votes add 11 problems to the TIR model (20 to 31) and 5 to DeepSeekMath RL (9 to 14). On AIME 2024 they double the TIR model (5 to 10) and add nothing to the others (1 to 1). Self-consistency needs the correct answer to be the single most common one; a weak model scatters its answers, a strong one concentrates them. This is why ranks 3 and 4, which pushed the number of votes from about 40 to 160 on DeepSeekMath RL, gained one or two problems, while Numina's change of model gained eight.
2. **Tools are worth about 7 MATH points on the public model, training is worth about 10 more.** DeepSeekMath RL goes from 51.7% to 58.8% when it is allowed to run code; Numina's TIR model, at the same size, reaches 68.2%. The second gap is the value of the data above.
3. **Chain-of-thought training alone is a modest gain.** The CoT model beats DeepSeekMath RL by 4 MATH points and by 4 AMC problems at maj@64, but it is no better on AIME. Stage 1 mostly exists to make Stage 2 work.

### Fitting it on two T4s

T4s have no bfloat16; the blog reports that casting the bf16-trained model to float16 degraded it and that float32 did not fit. Numina therefore quantised to **8-bit with GPTQ**, using the repo's [quantization.py](https://github.com/project-numina/aimo-progress-prize/blob/main/training/quantization.py): AutoGPTQ, 8 bits, group size 128, `desc_act=True`, calibrated on 256 samples drawn from their own training data. The published model is [NuminaMath-7B-TIR-GPTQ](https://huggingface.co/AI-MO/NuminaMath-7B-TIR-GPTQ). The writeup reports a small accuracy drop with no number attached, more than paid back by fitting more samples, plus a practical bonus: uploading the model to Kaggle was twice as fast. Generation ran in [vLLM](/blog/machine-learning/inference-frameworks/vllm-deep-dive) 0.4.2 with tensor parallelism over both GPUs (`quantization="gptq"`, `swap_space=0`). Background on the method is in the [weight-only quantization post](/blog/machine-learning/edge-ai/llm-quantization-weight-only-gptq-awq).

![Weights-only memory on a 32 GB ruler: 16-bit 7B weights take about 14 GB, 8-bit GPTQ about 7 GB, freeing room in the KV cache for 48 parallel samples](/imgs/blogs/kaggle-aimo-progress-prize-1-solutions-12.webp)

The arithmetic is weights only and approximate: about 7 billion parameters at 2 bytes is about 14 GB, at 1 byte about 7 GB, out of 32 GB across the pair. (The HF blog says a 16-bit model needs "approximately 32GB VRAM just to load the weights"; that figure fits 4-byte weights better than 2-byte ones, so read the ruler as our arithmetic, not theirs.) Everything not spent on weights is KV cache, which caps how many of the 48 samples run at once: a slightly worse model that samples 48 times in parallel beats a slightly better one that cannot.

### SC-TIR: self-consistency with tool-integrated reasoning

At inference, the algorithm is called SC-TIR (Algorithm 2 in the report):

1. Copy the prompt N times and send all copies to vLLM as one batch.
2. Sample each copy until it opens an output block, that is, until it has written a Python block and asks to see the result.
3. Execute that block and append its output, tracebacks included, to that copy's context.
4. Repeat for M rounds.
5. Prune traces that broke the protocol, then take a majority vote over the post-processed answers.

The final setting was **N=48 samples, M=4 rounds**, temperature 0.8 and 2,048 new tokens per generation. "Increasing either parameter did not improve performance, so we took a conservative approach to stay within the time limit"; no sweep table was published. One naming trap: the blog uses N for width and M for depth, while the repo notebook's markdown swaps the letters. The code is unambiguous: `num_samples=48`, `num_generations=4`.

![SC-TIR illustrated as four frames: 48 copies of a prompt advance through up to four code rounds, finished traces turn green, broken ones are pruned, and the survivors vote](/imgs/blogs/kaggle-aimo-progress-prize-1-solutions-7.webp)

Here is the outer loop as it appears in the repo's [`kaggle-solution.ipynb`](https://github.com/project-numina/aimo-progress-prize/blob/main/kaggle-solution.ipynb) (cell "Main loop", Apache-2.0):

```python
        for step in range(config.num_generations):
            samples = samples.map(
                generate_batched,
                batch_size=128,
                batched=True,
                fn_kwargs={"vllm": vllm, "sampling_params": sampling_params},
                load_from_cache_file=False,
            )
            samples = samples.map(
                process_code,
                num_proc=num_procs,
                load_from_cache_file=False,
                fn_kwargs={"restart_on_fail": config.restart_on_fail, "last_step": step == (config.num_generations - 1)},
            )
            done = samples.filter(lambda x: x["should_prune"] is True, load_from_cache_file=False)
            if len(done):
                completed.append(done)
            samples = samples.filter(lambda x: x["should_prune"] is False, load_from_cache_file=False)
        completed.append(samples)
        samples = concatenate_datasets(completed)
```

Line by line: the 48 copies of a problem live in a Hugging Face `datasets.Dataset`, so one round is two `map` calls. The first sends every live sample to vLLM in batches of 128, with a stop string of `` ```output\n ``: generation halts exactly when the model asks for its code to be run. The second applies `process_code` to each sample in parallel worker processes, which decides that sample's fate and runs its code. Samples flagged `should_prune` leave the pool; they are not discarded, they go into `completed`, because a sample that has produced its boxed answer is also flagged so that it stops generating. The loop runs `num_generations` (4) times, and whatever is still alive after the last round is added to `completed` too. A non-obvious consequence: the vote is over every sample that recorded an answer, finished early or late.

The fates are decided in `process_code`, which is where the method lives. The core of it, from the same notebook:

```python
    if not gen_text.endswith("```output\n") and ("answer is" in region_to_check or "\\boxed" in region_to_check):
        num_output_blocks = len(re.findall(r"```output(.*?)```", gen_text, re.DOTALL))
        if num_output_blocks == 0:
            print("The model hallucinated the code answer")
            sample["should_prune"] = True
            return sample
        if "boxed" in region_to_check:
            try:
                answer = normalize_answer(extract_boxed_answer(region_to_check))
            except Exception:
                answer = "-1"
        else:
            answer = normalize_answer(region_to_check)
        sample["model_answers"] = answer
        return sample
    if last_step:
        return sample
    if not gen_text.endswith("```output\n"):
        print("warning: output block not found: ", gen_text[-40:])
        if restart_on_fail:
            sample["gen_texts"] = sample["text"]
        else:
            sample["should_prune"] = True
        return sample
    code_result, _ = postprocess_completion(gen_text, return_status=True, last_code_block=True)
    truncation_limit = 200
    if len(code_result) > truncation_limit:
        code_result = code_result[:truncation_limit] + " ... (output truncated)"
    sample["gen_texts"] = gen_text + f"{code_result}\n```"
    return sample
```

`region_to_check` is the tail of the generation (its last 100 characters). Reading top to bottom:

- **Lines 1 to 6, the hallucination filter.** If the sample stopped with an answer phrase or a `\boxed` but never produced a single output block, it claimed a result without running any code. That sample is pruned with no answer. For a tool-integrated model this is the most common way to be confidently wrong, and the filter costs one regex.
- **Lines 7 to 15, record the answer.** Otherwise the boxed answer is extracted and normalised (or `-1` if extraction fails, which the vote later discards) and the sample stops generating.
- **Lines 16 to 17.** On the last round nothing is executed; there is no round left to read the output.
- **Lines 18 to 24, restart instead of prune.** If generation ended for any other reason (it hit the 2,048-token limit, or stopped without asking for output), the sample is reset to its original prompt (`restart_on_fail=True` in the final config). A broken sample becomes a fresh one rather than a lost vote, which keeps the effective width near 48.
- **Lines 25 to 29, execute and append.** Only the **last** Python block is run, by `postprocess_completion`, which writes it to a temp file with `math`, `numpy as np` and `sympy as sp` pre-imported, wraps the last line in `print(...)` if needed, and runs `python3` with a 5-second timeout; code mentioning `subprocess` or `venv` is refused. The output (or the traceback, with the temp path trimmed) is cut to 200 characters and appended inside a closed output block, ready for the next round.

![Four fates of an SC-TIR sample in one round: a boxed answer with no output block is pruned as hallucinated, a boxed answer after real output is recorded, a generation that did not end in an output block restarts from the prompt, and one that ends in an output block has its last Python block executed and appended](/imgs/blogs/kaggle-aimo-progress-prize-1-solutions-15.webp)

The vote is the shortest code in the notebook:

```python
def filter_answers(answers):
    def validate_answer_is_numeric(x, tolerance=0.2):
        try:
            x = round(float(x))
            f = float(x)
            if abs(x - f) > tolerance:
                x = -1
        except Exception:
            x = -1
        return x

    formatted = [validate_answer_is_numeric(a) for a in answers]
    filtered = [a % 1000 for a in formatted if a >= 0]
    return filtered


def get_majority_vote(answers):
    if not len(answers):
        return 0
    c = Counter(answers)
    value, _ = c.most_common()[0]
    return value
```

Every answer is parsed as a float and rounded; anything unparseable becomes `-1`; negatives are dropped; the rest are reduced mod 1000 and counted. If no sample produced an answer, the problem gets 0. Note what is **not** here: no penalty on 0 or small numbers, no penalty on numbers from the statement, no reward model, no weighting by trace quality. The winner used the plainest vote in the top four. (One small oddity: because `x` is rounded before `f = float(x)` is taken from it, the 0.2 tolerance check can never fire, so 12.6 counts as 13. It probably never mattered, since the model boxes integers.)

The counts in the four-frame figure above are illustrative; the point is that N and M are **fixed**. Numina tried early stopping and time-budget tricks and found they raised variance; the blog says SC-TIR "produced more robust results with significantly less variance" than the public notebook's approach on both internal evaluations and the public board. With problems in random order, early stopping lets the problem that happens to arrive first consume budget the last one needed. SC-TIR traded peak score for predictable runtime, a good trade on a 50-problem test.

Here is the control loop as an illustrative toy, not Numina's code: the "model" is a stub that emits canned Python, so the only real part is the loop that samples, executes, prunes and votes.

```python
# Illustrative toy of the SC-TIR control loop. Not Numina's code: the "model"
# is a stub that returns canned Python, so the loop logic is the only real part.
import random, re, subprocess
from collections import Counter

def run_python(code, timeout=5):
    """Execute one code block in a subprocess; return (ok, stdout or error)."""
    try:
        p = subprocess.run(["python3", "-c", code], capture_output=True,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, "TimeoutError"
    return p.returncode == 0, (p.stdout or p.stderr).strip()

def fake_model(trace, rng):
    """Stand-in for one vLLM sampling step: emit a code block or a final answer."""
    if "```output" in trace and rng.random() < 0.7:
        out = trace.rsplit("```output\n", 1)[1].split("\n```")[0]
        return f"So the answer is \\boxed{{{out}}}."
    good = "print(sum(1 for n in range(1, 1001) if (n%3==0 or n%5==0) and n%15))"
    sloppy = "print(sum(1 for n in range(1, 1001) if n%3==0 or n%5==0))"
    broken = "print(undefined_name)"
    return "```python\n" + rng.choices([good, sloppy, broken], [6, 3, 1])[0] + "\n```"

def sc_tir(problem, n=48, m=4, seed=0):
    rng = random.Random(seed)
    traces, answers = [problem] * n, []
    for _ in range(m):                      # at most m code rounds
        alive = []
        for t in traces:                    # in the real thing: one vLLM batch
            step = fake_model(t, rng)
            t += "\n" + step
            boxed = re.search(r"\\boxed\{(\d+)\}", step)
            if boxed:
                answers.append(int(boxed.group(1)) % 1000)
                continue
            code = step.split("```python\n")[1].split("\n```")[0]
            ok, out = run_python(code)
            if not ok:                      # prune traces whose code broke
                continue
            alive.append(t + f"\n```output\n{out}\n```")
        traces = alive
    return Counter(answers)

votes = sc_tir("How many n <= 1000 are divisible by 3 or 5 but not by 15?")
print(votes.most_common(), "->", votes.most_common(1)[0][0])
```

Run with `python3 -I`:

```console
[(401, 24), (467, 14)] -> 401
```

With seed 0 the stub's 48 copies end with 38 answers: 24 votes for the correct 401 and 14 for 467, the answer you get by forgetting to exclude multiples of 15. The remaining 10 copies were pruned for broken code or never boxed an answer within 4 rounds. The toy prunes on a code error where Numina feeds the traceback back to the model, which is the more forgiving choice; a model trained on ToRA traces has seen tracebacks and learned to repair its code. Even a sloppy sampler wins the vote when the correct program is the most likely one, which is the entire bet behind self-consistency.

### Validation was the real product

Numina built four offline sets and released them:

| Set | Rows | Content | How it was used |
| --- | --- | --- | --- |
| [aimo-validation-amc](https://huggingface.co/datasets/AI-MO/aimo-validation-amc) | 83 | AMC 12 2022 and 2023, multiple choice rewritten to integer answers | Closest to the private set; models solved about 60 to 65%; 5 to 10 seeds per run |
| [aimo-validation-aime](https://huggingface.co/datasets/AI-MO/aimo-validation-aime) | 90 | AIME 2022, 2023, 2024 | Hard problems and failure modes; 5 to 10 seeds |
| [aimo-validation-math-level-4](https://huggingface.co/datasets/AI-MO/aimo-validation-math-level-4) | 754 | MATH test level 4, integer answers | Large, low-noise check |
| [aimo-validation-math-level-5](https://huggingface.co/datasets/AI-MO/aimo-validation-math-level-5) | 721 | MATH test level 5, integer answers | Large, low-noise check |

On the AMC set, repeated over 5 to 10 seeds, SC-TIR varied by about 1 to 3%, that is, about 1 to 2.5 problems out of 83. The design combines two kinds of set on purpose: small sets that look like the test but are noisy, and large sets that are less like the test but stable. Every decision above, from data format to fixed N and M, was taken on these sets rather than on a public board that allowed two submissions a day. The final notebook still points `validation_set` at the AMC set.

### What Numina tried that failed

- **Larger models.** InternLM-20B, CodeLlama-33B and Mixtral-8x7B: DeepSeekMath-7B was "very hard to beat", and the big models were slow on 2 T4s with "mysterious timeouts".
- **On-policy KTO.** Sample 4 completions per Stage-2 prompt from the SFT model, label each by answer correctness, run KTO. It gave "a few percentage points" on internal evaluations and 27 on public, but the team ran out of time to apply it to the final SFT model; Tunstall later cited Kaggle infrastructure trouble in the final days. The blog guesses it might have been worth 1 to 2 more problems.
- **PPO and RLOO** with code-execution feedback and shaped rewards, on DeepSeekMath-7B-RL: "promising reward curves" but no significant gain, and slow.
- **Integer-only Stage 2 data.** Filtering the TIR traces to integer answers, to match the test, made the model "slightly" less robust than training on all solution types; the writeup's guess is that too few samples were left after filtering.
- **Model merging** with mergekit (DARE, TIES, WARP), of SFT with KTO or SFT with the public DeepSeekMath model: "significant regressions" internally.
- **Static KV cache plus `torch.compile`**: 2 to 3 times faster generation in plain transformers on an H100, cryptic errors on the T4s because accelerate could not shard a compiled model.

### Budget

About 10 hours on 8 H100s for both training stages (the report, which also covers a later 72B model, says 8 to 32 H100s and under 24 hours), GPT-4o generation for roughly 860k chain-of-thought rewrites and up to three passes over 100k tool traces, and at inference 48 x 4 generations per problem inside the average 10.8 minutes on two T4s. No time per problem was published.

**Assessment.** Numina won by seven problems, and the published evidence says where those seven came from. The inference algorithm is plain: 48 samples, 4 rounds, a vote with no tricks, close to what ranks 3 and 4 ran. The differences that carry the gain are, in order: the TIR training data (DeepSeekMath RL with tools 58.8% on MATH, Numina TIR 68.2%), the multi-step trace format (16 with one program, 27 and 29 with ToRA traces), and validation discipline that made two submissions a day enough. The 8-bit quantisation and the fixed budget are enabling choices, not sources of score. What is fragile: very little, which is the strength of the design. Fixed N and M make the runtime predictable, the restart rule keeps the effective width, and the hallucination filter is a one-line guard against the model's most likely failure. What is competition-specific: the 2,048-token cap, the mod-1000 vote and the T4 constraints. What transfers, and did transfer: the data recipe became NuminaMath, and the same sample, execute and vote loop is the skeleton of most [AIMO 2](/blog/machine-learning/learn-from-kaggle/aimo-progress-prize-2-published-solutions) entries. Against CMU_MATH's choice of a learned verifier on a weaker policy, Numina's choice of a better policy with a dumb vote won clearly; the report's AMC numbers suggest why, since a good policy already concentrates its votes on the right answer.

## Second and third place

### 2nd: CMU_MATH (22), a policy plus a judge

CMU_MATH is the team of Yangzhen Wu, Zhiqing Sun, Shanda Li, Sean Welleck and Yiming Yang at Carnegie Mellon (the Kaggle roster shows only Zhiqing Sun); the [ML@CMU blog](https://blog.ml.cmu.edu/2024/07/29/cmu-math-teams-innovative-approach-secures-2nd-place-at-the-aimo-prize/) calls it the best result by an academic team. Their material is the second richest in the competition: the [Kaggle writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/cmu-math-2nd-place-solution-all-code-and-datasets-), the [submission notebook](https://www.kaggle.com/code/edwardsun0909/aimo-2nd-place-solution) ("The configuration got private score 22"), a [GitHub repository](https://github.com/AIMO-CMU-MATH/CMU_MATH-AIMO) with the problem sets, both training sets, the data-collection and fine-tuning scripts, the ML@CMU blog with an ablation table the writeup lacks, and both models on Hugging Face ([policy](https://huggingface.co/AIMO-CMU-MATH/policy-model), [reward model](https://huggingface.co/AIMO-CMU-MATH/reward-model), MIT licence). The weighted-voting idea comes out of the team's own study of compute-optimal inference, later published as [Inference Scaling Laws](https://arxiv.org/abs/2408.00724) (Wu et al., 2024); the fine-tuning code base is from [Easy-to-Hard Generalization](https://arxiv.org/abs/2403.09472) (Sun et al., 2024).

The design uses both T4s for two different models: a fine-tuned DeepSeekMath-7B-RL **policy** in vLLM on one, and a separately fine-tuned DeepSeekMath-7B-RL **[outcome reward model](/blog/machine-learning/reinforcement-learning/reward-modeling-from-human-preferences)** (ORM) in Hugging Face transformers on the other.

**The policy.** Problems came from AMC, AIME and Odyssey-Math, integer answers only, with multiple-choice options deleted. The blog says GPT-4o (and DeepSeek-Coder-V2) was prompted few-shot to write sympy-based programs, 64 samples per problem, keeping the ones whose printed integer matched the answer; the repo's sampling script stops a problem after 32 correct solutions. The blog reports 2,600 problems and 41,160 pairs; the released `policy_train.json` has 41,135 pairs over 1,151 unique problems (1 to 71 solutions each, median 39), and the released problem files hold 2,150 problems, so some problems produced no correct program. Two details matter. Every training target is **a Python block only**, cut before the output, with no prose explanation after it: CMU trained a code writer, not a reasoner. And the generation cost was about USD 1,000, against the blog's estimate of more than USD 100,000 for Numina's data. Fine-tuning was full-parameter, 3 epochs, learning rate 2e-5 with cosine decay to 2e-7, 2% warmup, weight decay 0.1, sequence length 1,024, on 8 A6000s for "a few hours".

**The reward model's data** is the clever part. An ORM must see, for each problem, both right and wrong solutions, roughly balanced. The RL model produces only correct, similar solutions on easy MATH problems; the base model produces no correct ones on hard problems; and the fine-tuned policy, on AMC-type problems, "was unable to generate any incorrect solutions". So CMU built two **skill ladders**. On MATH they interpolated weights, $M_\alpha = \alpha M_{\text{RL}} + (1 - \alpha) M_{\text{Base}}$, for 8 values of $\alpha$ from 0.3 to 1.0, and drew 2 solutions per problem from each blend. On AMC, AIME and Odyssey they sampled 12 solutions per problem from the policy after 0, 1, 2 and 3 epochs of fine-tuning (epoch 0 is DeepSeekMath-7B-RL itself). Wrong answers that were not integers were dropped and positives and negatives held at exactly 1:1 per problem. The blog counts 7,000 problems and 37,880 pairs; the released `reward_train.json` has 30,304 rows over 4,477 problems, 15,152 of each label, and every problem is exactly balanced.

The interpolation is 14 lines in the repo's [`dataset_collect/interpolate.py`](https://github.com/AIMO-CMU-MATH/CMU_MATH-AIMO/blob/56e706fc64a97cf9b912b2424034b8bfe5f1d7a1/dataset_collect/interpolate.py#L5-L18). The repository has no top-level licence, so it is paraphrased here rather than copied: load the base model and the RL model; for every named parameter, if the name contains `embed` or `lm_head`, copy the RL model's tensor unchanged, otherwise write $(1 - \alpha)\,\theta_{\text{base}} + \alpha\,\theta_{\text{RL}}$; cast to bf16 and save. The one non-obvious line is the exception: the input and output embeddings are **not** blended, they always come from the RL model. Only the transformer blocks slide between the two endpoints, so every blend shares one vocabulary geometry and differs only in how it reasons. It is a [model soup](https://arxiv.org/abs/2203.05482) used backwards: not to get one better model, but to get a cheap family of worse ones.

![CMU_MATH's skill ladder: eight weight blends from alpha 0.3 to 1.0 feed right and wrong solutions into a 1:1 pile; base, policy and policy plus ORM solve 1, 2 and 4 of 10 training problems](/imgs/blogs/kaggle-aimo-progress-prize-1-solutions-9.webp)

Why a ladder? A judge learns nothing from a pile that is all right or all wrong. Blending gives models at every skill level in between, so each problem collects both correct solutions and plausible mistakes, the contrast the ORM must learn. Which cards are right in the figure is illustrative; the ladder, the counts and the 1:1 balance are from the writeup.

**The ORM itself** is DeepSeekMath-7B-RL with its output layer replaced by a 2-row head initialised at zero, trained for 2 epochs at learning rate 2e-5 with binary cross-entropy against the 0/1 label on **every target token** (the repo's `--train_on_every_token`), so it learns to judge a program at any prefix, not only at the end. Its input is the problem plus the code, not the prose; the writeup says so explicitly. At inference the score is the sigmoid at the last token. To make the checkpoint load as an ordinary causal LM, the export script tiles the 2-row head 51,200 times into the 102,400-row `lm_head`, which is why the published "reward model" looks like a language model.

**Inference.** The notebook runs the policy in vLLM 0.5.0 in fp16 with an fp8 KV cache, maximum length 2,800, on GPU 0, and the ORM in fp32 on GPU 1. Each problem gets **42 samples** at temperature 0.9 for up to **2 rounds**, 1,024 tokens per round, stopping when the model asks for code output. Here is the round body, as published in both the writeup and the notebook (the writeup presents it as code to reuse, and it is quoted with attribution):

```python
    for i in range(rounds):
        sampling_params = SamplingParams(temperature=T, top_p=1.0, n=1, max_tokens=1024, stop="```output")
        generated_texts = llm.generate(texts, sampling_params)
        next_round_texts = []
        completed = []
        print(len(generated_texts))
        for j, (text, generated_text) in enumerate(zip(texts, generated_texts)):
            new_text = generated_text.outputs[0].text
            completed = False
            if '```python' in new_text:
                try:
                    code_text = new_text.split('```python')[-1].split("```")[0]
                    code_result, CODE_STATUS = process_code(code_text, return_shell_output=True)
                    try:
                        result = int(float(code_result.strip()))
                        if result >= 0:
                            results.append(result % 1000)
                            result_texts.append((prompt + "```python" + new_text.split('```python')[-1]).split("```output")[0])
                        completed = True
                    except Exception as e:
                       code_result += "The code output is not an integer, final answer should be an integer."
                except Exception as e:
                    code_result = "Code execution fail"
                    pass
                if completed == False:
                    next_round_texts.append(text + new_text + "```output\n" + code_result + "\n```")
```

Line by line: each round samples one continuation per live text and stops at the output marker. Only the **last** Python block is run (`process_code` forces sympy symbols to be real and enforces a 7-second timeout). If the program prints something that parses as an integer, that integer is the answer: a non-negative one is recorded mod 1000 together with the text the ORM will score, which is the prompt plus **only that final code block**, and the sample is done. Note that this design never reads a `\boxed{}`; the program's output **is** the answer, which matches the code-only training targets. If the output is not an integer, the feedback sentence is appended and the sample goes to round 2; if execution throws, the output becomes "Code execution fail" and it also gets a second chance. A negative integer is silently dropped, and so is a sample that wrote no Python at all. A whole-run guard stops at 31,800 seconds, 8 hours 50 minutes.

The vote then weights each answer $a$ with $N_a$ samples by

$$
w(a) = N_a \cdot \left(\prod_{j=1}^{N_a} r_j\right)^{1/N_a}
$$

where $r_j$ is the ORM score of the $j$-th sample with that answer, and every score attached to answer 0 is divided by 10 first, because the policy produced 0 far too often. In the notebook this is `weighted_geometric_mean_times_num`: group the scores by answer, divide zeros by 10, take the number of samples times the geometric mean, return the arg-max. A plain-sum function sits unused next to it.

The writeup's own example shows why the geometric mean. The true answer 211 had one sample scored 0.75. A wrong answer 50 had three samples scored 0.85, 0.03 and 0.15. A plain sum gives 50 a weight of 1.03 and picks it; the single best score, 0.85, also picks it; $N \times$ geometric mean gives 50 a weight of $3 \times (0.85 \cdot 0.03 \cdot 0.15)^{1/3} = 3 \times 0.157 = 0.47$, below 211's 0.75. One confident sample cannot carry an answer whose other samples the judge distrusts.

![The writeup's example under three voting rules: answer 211 with one sample at 0.75, answer 50 with samples at 0.85, 0.03 and 0.15; plain sum gives 50 1.03 and max score gives it 0.85, both wrong, while N times the geometric mean gives 50 only 0.47 and picks the correct 211](/imgs/blogs/kaggle-aimo-progress-prize-1-solutions-17.webp)

![Three voting rules on the same 12 illustrative samples: plain majority picks 15, a number from the statement; a penalised vote and a reward-model geometric-mean vote both pick the correct 401, while the single highest-scored sample would have picked 533](/imgs/blogs/kaggle-aimo-progress-prize-1-solutions-8.webp)

The figure runs three voting rules over the same 12 invented samples for the problem from earlier. Plain majority picks 15, a number lifted from the statement, with 4 votes to the correct answer's 3. Down-weighting suspicious answers or weighting by a reward model's geometric mean both recover 401, and the bottom note shows why CMU did not use the maximum score: the single best-scored sample is a wrong 533. The toy below reproduces the numbers; it is illustrative, not either team's code.

```python
# Illustrative toy: three ways to turn 12 sampled answers into one.
# Not any team's code; answers and reward scores are invented.
from collections import Counter, defaultdict
from math import prod

STATEMENT_NUMBERS = {1000, 3, 5, 15}
samples = [  # (final answer, toy reward-model score)
    (401, 0.8), (401, 0.7), (401, 0.9),
    (467, 0.6), (467, 0.5),
    (15, 0.3), (15, 0.2), (15, 0.4), (15, 0.1),
    (0, 0.9), (0, 0.1),
    (533, 0.95),
]

def plain_majority(s):
    return Counter(a for a, _ in s).most_common(1)[0][0]

def penalised_majority(s, w=0.25):
    votes = defaultdict(float)
    for a, _ in s:
        suspicious = a < 10 or a in STATEMENT_NUMBERS
        votes[a] += w if suspicious else 1.0
    return max(votes, key=votes.get), dict(votes)

def orm_weighted(s):
    scores = defaultdict(list)
    for a, r in s:
        scores[a].append(r)
    weight = {}
    for a, rs in scores.items():
        w = len(rs) * prod(rs) ** (1 / len(rs))   # N x geometric mean
        weight[a] = w / 10 if a == 0 else w      # answer 0 divided by 10
    return max(weight, key=weight.get), {a: round(w, 2) for a, w in weight.items()}

def best_single_score(s):
    return max(s, key=lambda x: x[1])[0]

print("plain majority  :", plain_majority(samples))
print("penalised vote  :", penalised_majority(samples))
print("ORM N x geomean :", orm_weighted(samples))
print("max single score:", best_single_score(samples))
# plain majority  : 15
# penalised vote  : (401, {401: 3.0, 467: 2.0, 15: 1.0, 0: 0.5, 533: 1.0})
# ORM N x geomean : (401, {401: 2.39, 467: 1.1, 15: 0.89, 0: 0.06, 533: 0.95})
# max single score: 533
```

The 0.25 weight in `penalised_majority` is borrowed from codeinter's rule for small integers; after exams' real rule, subtracting 5% and 10% of the candidate count, is dissected in the next section.

**What the ablations say.** The writeup has one number: on the 10 public training problems, the base model solved 1, the fine-tuned policy 2 (majority vote over 32 samples, per the blog), and the policy plus ORM 4; in two of the problems the policy had generated correct solutions that the majority vote buried. Ten problems is a tiny sample. The blog adds a fuller ablation on a MATH subset "in which the problems are similar to AIMO problems" (size not given):

| Model | Output format | Inference | Accuracy |
| --- | --- | --- | --- |
| DeepSeek RL 7B | Text only | Greedy | 54.02% |
| DeepSeek RL 7B | ToRA | Greedy | 58.05% |
| DeepSeek RL 7B | ToRA | Greedy + self-refine | 60.73% |
| DeepSeek RL 7B | ToRA | Maj@16 + self-refine | 70.46% |
| DeepSeek RL 7B | ToRA | Maj@64 + self-refine | 72.48% |
| Fine-tuned policy | ToRA | Maj@16 + self-refine | 74.50% |
| Fine-tuned policy | ToRA | Maj@64 + self-refine | 76.51% |

![CMU_MATH's ablation ladder on a MATH subset: text-only greedy 54.0%, tool format 58.1%, self-refine 60.7%, 16 votes 70.5%, 64 votes 72.5%, fine-tuned policy at 16 votes 74.5% and at 64 votes 76.5%](/imgs/blogs/kaggle-aimo-progress-prize-1-solutions-16.webp)

Read as a ladder: the tool format is worth +4.0 points, self-refine (the feedback round) +2.7, sixteen votes +9.7, the jump from 16 to 64 votes only +2.0, and fine-tuning +4.0 at 16 votes and +4.0 at 64. Voting is the single largest step, and it saturates fast. Fine-tuning is worth about as much as the tool format. The table has no row for the ORM, so the reward model's contribution rests on the 2-to-4-of-10 result alone.

**What did not help**, from the writeup, all measured on their 50-problem validation set (released, scores never published): de-duplicating similar solutions in the policy data; adding GPT-4's wrong solutions to the policy data; keeping all sampled solutions in the ORM data instead of balancing; and label ratios from 1:2 to 2:1 instead of exactly 1:1.

**Assessment.** The two components carry different evidence. Fine-tuning is the better-measured gain: +4 points on the MATH subset, on top of a 72% baseline, for USD 1,000 of data. The ORM is the more original idea and the less measured one; its whole public case is two extra problems out of ten, plus the general result from the team's scaling-law study that weighted voting beats both majority voting and best-of-n. The geometric mean is well chosen for a 7B judge that is often overconfident: it rewards answers the judge likes consistently rather than once. The cost is real: half the hardware goes to scoring, so the policy gets one T4 and 42 samples where Numina had two T4s and 48 samples with 4 rounds, and code-only targets mean the policy cannot reason in prose between programs. Compared with Numina, CMU bet on choosing better among weaker samples and Numina on making the samples better; on this hardware, the second bet was worth 7 more problems. The ORM recipe, especially the interpolation ladder for manufacturing balanced right and wrong solutions, transfers directly to any verifier you need to train without human labels.

### 3rd: after exams (21), no fine-tuning at all

after exams (David Dinucu-Jianu, Cătălin Grîu, Catalin Brita and mirceatlx) is the strongest argument that inference engineering alone was worth something. Their material: the [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/after-exams-3rd-place-solution) and its comment thread, the [final notebook](https://www.kaggle.com/code/davidd2/3rd-place-solution-afterexams), a second [notebook](https://www.kaggle.com/code/davidd2/vllm-continous-generation-with-code-outputs) with the unselected "continuous generation" variant, the [vllm-bf16](https://github.com/RD211/vllm-bf16) repository (Apache-2.0, David Dinucu-Jianu's GitHub account RD211), and an August 2024 [video interview](https://www.youtube.com/watch?v=r51fCc6qGgc) with the team. The interview numbers below come from auto-generated captions and are flagged as such.

**The pipeline.** They took Abdur Rafae's public notebook and its un-finetuned DeepSeekMath-7B-RL, and moved generation from transformers to vLLM: one model split over both T4s with tensor parallelism, fp16 weights, `max_model_len=4000`. The code comment is blunt: "We found that using fp16 for the kv_cache improved the score" (the alternative was fp8). Instead of sampling one solution at a time, every candidate for a problem is generated in **one batch**, each iteration a single `llm.generate` call over every live branch, at temperature 0.9 with 2,000 tokens per iteration and up to **7 code-execution iterations** (the writeup: "a large number of iterations >6 helped the score"). Code blocks from the whole batch are written to files and executed in parallel by a shell runner with a 4-second timeout, `open()` disabled and `from sympy import *` prepended. A branch whose code output repeats its previous one is pruned.

Candidates come from two prompts, a chain-of-thought prompt and a sympy "Approach:" prompt, in a fixed 3:4 ratio ("These prompt ratios we found were the best from all we tried"). How many candidates a problem gets is **not** a constant. Before each problem, `maximize_prompt_counts` scales the 3:4 pair by the largest factor (from 0.1 up to 50, in steps of 0.01) such that the problems left, times the predicted time for that many candidates, still fits the remaining budget of 8.2 hours (8.4 on the last problem). The prediction comes from a table of 21 measured timings, for example 7 candidates in 76 seconds, 175 in 622 and 348 in 2,358, updated after every problem with an exponential moving average, $0.3 \times$ measured $+ 0.7 \times$ old. The writeup puts the typical count at **120 to 160 candidates per problem**; the interview says about 140 on average. Early exit fires after any iteration once 10 or more answers are in and the leader holds over half of them, or the gap between the top two exceeds the number of live branches.

**The forced answer.** If a branch finished with no code and no parsable `\boxed{}`, it is not thrown away. From the notebook (cell 22; Kaggle notebooks are Apache-2.0 by default, which the page was not checked for, so it is quoted with attribution):

```python
                output = process_text_output(prompt + text)
                if output != -1:
                    solutions.append([output, prompt+text])
                    _solutions[output].append(prompt+text)
                elif not '\\boxed{' in text and not pc.forced_output:
                    print("Forcing output on next turn.")
                    # We force the model to output the result in boxed by appending the line below.
                    prompts_and_code_new.append(
                        SolutionDetails(prompt=prompt + text + "\nThe final answer is \\boxed{",
                                        cummulative_code=cummulative_code,
                                        last_executed_code_result=-1,
                                        error_count=code_error_count,
                                        forced_output=True)
                    )
```

A branch with an answer joins `solutions`. A branch without one, which has not been forced before, is re-queued with the literal text `The final answer is \boxed{` appended, so on the next iteration the model has to write a number. The `forced_output` flag makes it a one-shot rescue. The effect is to turn traces that ran out of road (most often by hitting the per-iteration token cap) into votes instead of waste.

**The scoring rule** is where most of the design is, and it is richer than the writeup's one paragraph suggests:

```python
    counts = defaultdict(int)
    for i in solutions:
        try:
            i[1] = i[1].lower()
            i[0] = process_text_output(i[1])
            # We only give a small number of points for purely text based answers.
            counts[i[0]]+=0.05
            code_outputs = [j.split('\n```')[0] for j in i[1].split('```output\n')[1:]]
            # We instead give most of it if the code agrees with the text output.
            for code_output in code_outputs:
                try:
                    if i[0] == int(code_output):
                        counts[i[0]]+=0.8
                except:
                    nums = extract_numbers(code_output)
                    for n in nums:
                        if i[0] == n:
                            counts[n]+=1.0 # 1.0 here was the best on validation but it should probably be the same as the one above.
        except:
            pass
    counts[-1] = -123123
    for i in range(0,11):
        counts[i]-= 0.05 * (prompt_counts[0] + prompt_counts[1])
    for num in extract_numbers(problem):
        counts[num]-=0.10 * (prompt_counts[0] + prompt_counts[1])
    best_solution = max(counts, key=counts.get)
```

(A few comment, blank and `print` lines are omitted.) Line by line: a candidate's boxed answer earns only **0.05** on its own. It earns **0.8** more for every code output in its trace that is exactly that integer, and 1.0 for every number inside a non-integer output that matches. So a vote is really a vote of the code: a prose answer that no program ever printed is worth one sixteenth of one that a program confirmed. Unparseable answers (`-1`) are buried. Then two penalties, both scaled by the number of candidates $N$ so they mean the same thing at 40 and at 160 candidates: every answer from **0 to 10 inclusive** loses ${0.05N}$, and every number that appears in the problem statement loses ${0.10N}$; they stack. With 140 candidates, that is 7 points off any small answer and 14 off any number copied from the statement. The earlier version of this post called the threshold "below 10" (the writeup's wording) and said the size was unpublished; the code says 0 to 10 and 5% and 10%.

![after exams' scoring rule on an illustrative tally with the real weights: 0.05 per boxed answer, 0.8 per agreeing code output, minus 5% of N for answers 0 to 10 and 10% of N for numbers in the statement; with N = 140 a small in-statement answer drops from 20 to -1 and 401 wins](/imgs/blogs/kaggle-aimo-progress-prize-1-solutions-18.webp)

![after exams: an appended final-answer phrase lets a cut-off trace vote, small and in-statement answers are down-weighted, and the full penalty scores 21 private versus 20](/imgs/blogs/kaggle-aimo-progress-prize-1-solutions-10.webp)

**What the ablations say.**

| Variant | Score | Source |
| --- | --- | --- |
| Final: fp16 vLLM, fp16 KV cache, both penalties | 21 private | leaderboard |
| Same, but penalising only 0 (plus in-statement numbers) | 20 private | David Dinucu-Jianu, writeup comments |
| bf16 vLLM builds (full, attention and KV only, all but MLP) | best validation score, never above 25 public, "not stable enough" | writeup |
| An earlier version of the final pipeline | 26 to 27 public | writeup |
| Continuous generation with code output injected by a logits processor | could not be made to score as high in time | writeup |
| Penalties added, on their validation set | 23 to 25 to 27 | interview (auto-captions) |
| More than about 50 generations | plateau on validation, but more helped stability | interview (auto-captions) |

The small-number penalty was worth exactly one private problem. The same comment adds that most wrong small answers were also numbers in the statement, and Geremie Yeo, outside the top 20, measured the failure this targets: under the baseline, 25 of 61 AIME 2022 to 2024 problems had a single-digit modal answer. The GPUs sit idle while code runs; the team did not overlap generation and execution because "on our validation set more generations did not improve the score".

**The bf16 detour** is the most technical artifact any AIMO 1 team published. DeepSeekMath was trained in bf16; the T4 cannot compute in bf16, and fp16 has a narrower range. The [vllm-bf16](https://github.com/RD211/vllm-bf16) fork of vLLM 0.4.0.post1 does two things. It disables the compute-capability check that refuses bf16 on old GPUs (`if False:` in place of the guard in `vllm/worker/worker.py`), and in `llama.py` it computes attention in fp32 and casts back:

```python
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q.to(torch.float32), k.to(torch.float32), v.to(torch.float32), kv_cache, attn_metadata).to(torch.bfloat16)
        output, _ = self.o_proj(attn_output)
```

A later commit also moves the RMSNorms to fp32 and reverts an fp32 linear layer. Weights and activations stay in bf16 storage, so the model sees the number format it was trained in, while every operation the T4 cannot do in bf16 happens in fp32. The repo's six releases (`only_attention_in_bf16`, `everything_but_mlp`, `faster_layer_norm` and others) are the ablation trail: the MLP in bf16 "made the model very slow". It produced their best validation score and never beat 25 on public, so it was not selected, and the team chose the older fp16 version for the final "due to the possibility of having ties in the final leaderboard", an honest note about how much luck sits in a 50-problem score.

**Assessment.** after exams got 21 from a model nobody fine-tuned, and the evidence says the gain came from three places. **Throughput** (vLLM batching instead of one-at-a-time transformers generation) bought roughly three times the candidates of the 42-sample designs; the team itself says the count plateaus around 50 on validation, so its main value was stability rather than accuracy. **The scoring rule** is the cleverest part: weighting by code agreement and penalising the answer shapes broken programs produce is a cheap verifier, and the one ablation published credits the small-number half with one problem. **The time-scaled budget** guarantees all 50 problems get answered without the variance of a fixed early-stop rule. Against Numina's plain vote this is far more engineered and still 8 problems behind, which is the competition's lesson in one comparison: prior knowledge about wrong answers is worth a problem or two; a better sampler is worth eight. The rule transfers well to any self-consistency system with an executable channel: trust answers the program printed, distrust answers the statement suggested.

## Ranks 4 to 20, by approach family

### Inference-only, buy more votes: codeinter (4th, 21)

codeinter (Zonglin Han, winter2003, Yz H, Huihuang Lv and Aristotle.Chen) published a [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/codeinter-4th-place-solution) and the [submission notebook](https://www.kaggle.com/code/winter2003/4th-dual-gpu-reasoning-and-comparing-answers), whose intro says a rerun reproduces "the private leaderboard score of 21". No repository. They built on Abdur Rafae's notebook through another user's (Anren's) reorganisation, with two prompts, one chain of thought and one write-code, chosen at random in proportion to how many answers each has produced so far.

**Two GPUs, two samplers.** Unlike the top three, codeinter stayed on Hugging Face transformers, not vLLM. Their distinguishing idea was to treat the two T4s as **two independent samplers**: one full copy of DeepSeekMath-7B-RL per GPU, each running its own repetitions of the same problem, in parallel through a `ThreadPoolExecutor`. The writeup says this raised the total repetitions per problem "from 21 to 30-40". The earlier version of this post read that as a 21, 30, 40 sequence; it is one change, from one GPU to two. The code sets 21 repetitions per GPU, so up to 42 before early stopping, at temperature 0.9, top-p 1.0 and 2,048 new tokens, with seed 243. The merge is plain:

```python
def concat_two_output(output_dir, pid):
    '''将两个输出合并为一个'''
    with open(f'{output_dir}/occurences/occurences_p{pid}_cuda0.json', 'r', encoding='utf-8') as f:
        output0 = json.load(f)
    with open(f'{output_dir}/occurences/occurences_p{pid}_cuda1.json', 'r', encoding='utf-8') as f:
        output1 = json.load(f)
    output = {}
    for i in range(len(output0)):
        output[output0[i][0]] = output0[i][1]
    for i in range(len(output1)):
        if output1[i][0] in output:
            output[output1[i][0]] += output1[i][1]
        else:
            output[output1[i][0]] = output1[i][1]
    output = sorted(output.items(), key=lambda x: x[1], reverse=True)
    return output, output[0][0] if len(output) > 0 else 0

def parallel_prediction(output_dir, pid, input_data):
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = executor.map(model_predict, [llm0, llm1], [input_data, input_data])
        results = list(results)
    occurences, best_answer = concat_two_output(output_dir, pid)
    return occurences, best_answer
```

(From the notebook, cell 2; the docstring means "merge the two outputs into one", and a `print` and a one-line helper are omitted.) Each GPU writes its weighted answer counts to its own JSON file; the merge adds the two dictionaries and takes the arg-max, with 0 as the fallback. The files are also the communication channel while the problem runs: each GPU reads the other's file, and once **its own best count plus the other's reaches 7**, it stops. This is the "terminate the slower GPU" trick the writeup describes, and it is not in the earlier version of this post. Per GPU, a repetition loop also stops when its top weighted count passes 5.

**The TimeManager.** The second idea is the adaptive budget Numina rejected. The code:

```python
    def get_next_attempts(self):
        # 获取下一道题目的尝试次数
        if self.current_problem >= self.total_problems:
            # 如果题目已做完，返回0次尝试
            return 0
        remaining_time = self.total_time - self.time_spent  # 剩余时间
        remaining_problems = self.total_problems - self.current_problem  # 剩余题目数
        average_time_per_problem = remaining_time / remaining_problems  # 平均每题可用时间
        if self.current_problem == 0 or self.time_spent / self.current_problem <= average_time_per_problem:
            # 如果当前在计划时间内或时间富余，保持默认尝试次数
            next_attempts = self.default_attempts
        else:
            # 如果落后于计划时间，减少尝试次数
            next_attempts = max(1, int(self.default_attempts * (average_time_per_problem / (self.time_spent / self.current_problem)) * 0.8))
        return next_attempts
```

The Chinese comments read: get the attempts for the next problem; none left, 0 attempts; remaining time; remaining problems; average time available per problem; on schedule, keep the default; behind schedule, reduce. So: compare the average time spent per finished problem with the time available per remaining problem (31,500 seconds in total). If on schedule, keep 21. If behind by a ratio $r$, the next problem gets $\max(1, \lfloor 21 \cdot 0.8 / r \rfloor)$ attempts: shrink in proportion to the overrun, **then** take another 20% off as a safety margin. The earlier version of this post described it as a flat 0.8 factor; it is proportional, and the 0.8 means even a 1% overrun drops the count from 21 to 16.

![codeinter's TimeManager as a step chart: on schedule each GPU keeps 21 attempts; behind schedule attempts fall to 16 at an overrun of 1.01, 13 at 1.25, 11 at 1.5, 8 at 2 and 5 at 3](/imgs/blogs/kaggle-aimo-progress-prize-1-solutions-19.webp)

**The other rules.** Problems containing `[asy]` (geometry with a drawn figure) get at most 3 attempts per GPU, since any local success looked like memorisation. Code revision is capped at 3 rounds (`while_limit=6`, two loop passes per code round), and a repetition that exceeds it, or repeats an identical code error, is discarded. In the vote, answers 0 to 5 count 0.25 and everything else 1, with the code answer and the text answer recorded as separate entries. The writeup says that when the code output was invalid (an error, a decimal, a complex number) they skipped the text answer as "almost always incorrect"; in the released code only repeated errors and over-limit repetitions drop a run, so treat that as the stated intent. One mechanism is in the notebook and not the writeup: when a runner-up answer has a merged count above 15, the model is asked twice, with the two solutions in swapped order, which of them is correct, and the leader is replaced only if both judgments agree. With the stop at 5 per GPU it can rarely fire.

**Validation.** The 50 latest AMC 12A problems from 2020 on, without `[asy]`, taken from a 71k Art of Problem Solving dump, scored about 21 locally and correlated well with the public board. Their seed experiment is the most-cited number of the competition: "different seeds could result in a 3-point score difference" on public.

![codeinter: one model per T4 fills its own bucket of answers, a TimeManager cuts attempts when the clock is behind, [asy] problems get 3 attempts per GPU, small integers vote at 0.25](/imgs/blogs/kaggle-aimo-progress-prize-1-solutions-11.webp)

**Assessment.** The design reads as one bet: on hardware this slow, independent parallel sampling is the only free lunch, so take all of it, and then stop spending it where it cannot pay (geometry with a picture the model cannot see, problems that arrive when the clock is already behind). Its gain over the baseline is small and unmeasured in isolation: the writeup gives no score per component, and with 3 problems of seed noise, 21 against the baseline's 20 is inside it. The dual-sampler idea is the most transferable part, since a 7B model fits on one T4 and two replicas beat one sharded model for throughput when the work is many independent samples. It directly contradicts Numina's fixed N and M, and both finished in the money; the difference is that Numina's fixed budget was validated, while the TimeManager's benefit was never measured.

### The control experiment: Conor #2 (5th, 20)

When another competitor asked for the 5th-place solution ([thread](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/523125)), conor replied that his selected submissions were **unmodified forks of the Early Sharing Prize winner's notebook**, picked automatically by Kaggle, and that he had **declined the prize money** because the work was not his. He made the fork public as "[AIMO: Fork of 23 Public Score](https://www.kaggle.com/code/conormacamhlaoibh/aimo-fork-of-23-public-score)". Diffing it against Abdur Rafae's published notebook shows it is a fork of a copy already ported to the new evaluation API: the loop order is inverted (a comment signed "LEWIS" explains the new API forbids repeated calls on the same problem) and repetitions drop from 22 to 17 ("Original notebook had 22 but times out"). Prompts, sampling, code execution and the vote are identical. The 23 public comes from the notebook's title, since public scores are gone from the API; the 20 private is on the leaderboard. Another competitor's reply sums up its value: it shows "where the high end of the variance was for that notebook". It is the best single measurement of what the shared baseline was worth, and the reason to read ranks 3 to 5 as "baseline plus small, real, noisy improvements" rather than as distinct methods.

### The baseline everyone forked: Abdur Rafae's notebook

Since three of the top five built on it and one submitted it unchanged, the [Improved Code Interpretation](https://www.kaggle.com/code/abdurrafae/improved-code-interpretation) notebook deserves its own dissection. It loads DeepSeekMath-7B-RL in transformers, split by hand across the two T4s (embeddings and layers 0 to 21 on GPU 0, layers 22 to 29 and the head on GPU 1; he reports the manual map was faster than a balanced one). It samples at temperature 0.9 for up to 2,048 tokens, alternating a chain-of-thought prompt and a sympy code prompt at random in proportion to which has produced more answers, and runs **22 repetitions** per problem on the private run. Generation stops at each code block; the code runs with a 7-second timeout, and its output is appended for the model to continue. The heart of that loop:

```python
            while (stop_word_cond) and (ALREADY_GEN<(TOTAL_TOKENS)):
                if (decoded_output[-len("```python"):]=="```python"):
                    temperature_inner=temperature_coding
                    top_p_inner = top_p_coding
                    prompt = decoded_output
                else:
                    temperature_inner=temperature
                    top_p_inner = top_p
                    try:
                        if (decoded_output[-len("``````output"):]=="``````output"):
                            code_text = decoded_output.split('```python')[-1].split("``````")[0]
                        else:
                            code_text = decoded_output.split('```python')[-1].split("```")[0]
                        cummulative_code+=code_text
                        code_output, CODE_STATUS = process_code(cummulative_code, return_shell_output=True)
                        if code_error==code_output:
                            code_error_count+=1
                        else:
                            code_error=code_output
                            code_error_count = 0
                        if not CODE_STATUS:
                            cummulative_code = cummulative_code[:-len(code_text)]
                            if code_error_count>=1:
                                break
                    except Exception as e:
                        code_output = -1
```

(Cell 17, `print` lines omitted; Kaggle notebook, quoted with attribution.) Three ideas are packed in here that every descendant kept. Code is **cumulative**: each new block is appended to all earlier successful code and the whole thing re-run, so the model can define a function in one block and use it in the next. A failing block is removed from the cumulative code again, so one error does not poison the rest. And the **same error twice** ends the repetition: a model that cannot fix its bug in one try rarely fixes it in three. When the output is valid it is pasted back as an output block and generation resumes with the cached keys and values (`past_key_values`), so a round costs only the new tokens.

The vote is a plain `Counter` over code answers and text answers, recorded as separate entries ("better when testing on public LB", he wrote), with two shortcuts: stop a problem once one answer has more than 5 votes, and skip a problem on later passes while its best count exceeds $\sqrt{j}$ at repetition $j$. It scored 20 on public at publication in April 2024; later variants were "stuck at 23".

His [train versus leaderboard post](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/499464) is the most useful small dataset of the competition, because it shows why nobody could validate on the 10 public training problems:

| Public LB | Train score (of 10) | Submissions |
| --- | --- | --- |
| 23 | 1 | 2 |
| 23 | 0 | 1 |
| 21 | 1 | 1 |
| 20 | 1 | 1 |
| 20 | 0 | 1 |
| 19 | 4 | 1 |
| 19 | 1 | 2 |
| 17 | 2 | 1 |
| 16 | 2 | 2 |
| 15 | 2 | 1 |
| 15 | 1 | 2 |
| 14 | 2 | 1 |
| 13 | 1 | 1 |
| 7 | 1 | 1 |

The best training score, 4 of 10, came with 19 on public; the best public scores, 23, came with 0 or 1 of 10. The host later explained that the 10 training problems were "intentionally chosen to be at or above average difficulty". Read this table next to CMU_MATH's headline result, which is measured on exactly these 10 problems, and next to Numina's four validation sets, and the competition's validation story is complete: the teams that built their own sets could see what they were doing.

**Assessment.** The notebook's value was not any single trick but that it made tool-integrated sampling **reproducible** for 1,161 teams within weeks. Its design limits are also clear from the descendants: transformers generation and one-at-a-time sampling cap it at about 20 samples per problem in nine hours, which is exactly what after exams (vLLM batching) and codeinter (two replicas) attacked, and its plain vote is what after exams and CMU replaced. Rafae himself finished 17th with 19.

### No writeup: ranks 6 to 20

Fifteen teams, no published method. Here is everything that is known:

- **Rank 7** is a deleted account. Mid-competition, a 27-of-50 account in 3rd place on public vanished and commenters suspected a multi-account; whether rank 7 is that account is unverified.
- **Rank 10, curiousgeorge**, posted only about a dataset upload failure.
- **Rank 17** is Abdur Rafae himself, author of the baseline notebook. His final configuration is not documented.
- **Ranks 6, 8, 9, 11 to 16, and 18 to 20**: nothing posted.

## The long tail: eight writeups below the top 20

Eight more teams published, all from 36th place down, all on the same public DeepSeekMath-7B-RL notebook line as ranks 3 to 5. They group into three families.

**Spend the clock better.** Four writeups are about time, not models.

- **36th, The AI of Pi (18).** Started from Abdur Rafae's notebook, tightened answer parsing, stopped a problem early once the top answer led the runner-up, and banked the saved round for the next problem; validation showed easy problems settle in 10 or 11 samples, so they gave the second half of the private run about 21 and the first half about 11. A multiple-choice re-ask and a student-teacher check were dropped as unstable. ([writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/the-ai-of-pi-aimo-36th-place-solution))
- **41st, HayatoFujihara (18).** Two prompts (a sympy plan-then-code prompt and a chain-of-thought prompt), each repeating "Be skeptical of your answers." three times, which he found most effective on the public board; temperature 0.7; and a per-problem time budget with a shared reserve for hard problems that stops early once an answer has 4 votes after 12 minutes or 2 votes after 15. ([writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/hayatofujihara-41st-place-solution))
- **96th, Ichigo_E (17).** Found inference faster on one P100 than on two T4s, raised repetitions to 27 and changed nothing else; it scored 23 on public. ([writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/517137))
- **565th, ISAKA Tsuyoshi (14).** A strict parser that rejects negative, float, out-of-range and unevaluable answers took his public score from 14 to 19 with nothing else changed; he also compared Thompson sampling with a simple sequential selection and kept the latter for stability. The selected public-20 submission then failed on the private rerun. ([writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/isaka-tsuyoshi-public-lb20-private-fail-write-up))

**Re-implement the sampler.** Two writeups rebuilt the generation loop for throughput.

- **53rd, MoriBob (18).** Asynchronous vLLM inference (about 1.5 times faster than Transformers, and nearly 6 times with `AsyncLLMEngine`, in their rough benchmark), a re-ask that turns the top 5 answers into a multiple-choice question, and validation on AIME 1983 to 1986, which correlated best with the public board. ([writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/moribob-53rd-place-solution))
- **56th, Mccocoful (18).** Rebuilt DeepSeek's own tool-integrated evaluation loop in vLLM with `pebble` for parallel code execution: 50 solutions to a depth of 3 in about 4 minutes. A last-minute three-shot prompt reached 23 on public; a change from 2,048 to 4,096 maximum tokens moved private by 2 with no public change. ([writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/516856))

**Judge the candidates.** Two writeups tried to replace the head count.

- **50th, LeiZhou (18).** The scored notebook was plain vLLM with 60 samples and a majority vote. His unscored second approach, which missed the deadline by hours, sampled 8,000 problems 64 times, kept those with accuracy between 0.05 and 0.95, auto-labelled the solutions by answer and trained a token-level binary reward model to pick among high-scoring candidates, the same idea as CMU_MATH's. ([writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/516909))
- **755th, Yasser (13).** "Interactive coding", which runs partial code and writes each variable's true value back as a comment, and pairwise "solution comparison" by the model itself instead of a vote; both were too late to test properly. ([writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/517303))

The long tail confirms the top-4 story from below. All eight scored between 13 and 18 with tweaks to time, parsing and sampling, and the two public scores of 23 they report (96th, 56th) landed at 17 and 18 on private. The only long-tail idea that matches what separated the top 2, a learned judge trained on self-generated right and wrong solutions, is the one that never got scored.

## What the forum taught everyone

- **Abdur Rafae, "Improved Code Interpretation".** DeepSeekMath-7B-RL plus code execution plus majority vote, public early. Ranks 1, 3 and 4 credit it, rank 5 forked it unchanged, and its author finished 17th.
- **Chan Kha Vu, "Solutions to 10 samples in train set".** Solved every training problem by hand and found a wrong label, which the organisers fixed.
- **Tong Hui Kang** predicted code-tool plus voting designs well before the end, and was right.
- **Khoi Nguyen** asked whether a team at 47 of 50 would really hand over its solution for about USD 800,000. Moot: the best score was 29.

On the **shake-up**: it cannot be measured, because public scores are gone from the API. The indirect evidence (3 problems of seed variance, a 23-public fork landing at 20 private, eight teams tied at 20, a final-scores comment reading "Yikes talk about shakeup! Random seed not in my favour") points one way, but any public-versus-private chart would be fabricated, so this post has none.

## What did not work

Aggregated across the four writeups, their comment threads, notebooks and the teams' blogs:

| Tried | Result | Reported by |
|---|---|---|
| Larger bases (InternLM-20B, CodeLlama-33B, Mixtral-8x7B) | Slow, timeouts, no better than DeepSeekMath | Numina |
| Integer-only filtering of Stage-2 data | Slightly less robust than keeping all solution types, likely because too few samples were left | Numina |
| PPO and RLOO with a code-execution reward | Promising reward curves, no significant gain, slow | Numina |
| Model merging (DARE, TIES, WARP) | Significant regressions | Numina |
| Static KV cache plus `torch.compile` | 2 to 3x faster on H100, broke on T4 | Numina |
| Early stopping and time-budget tricks | Higher variance | Numina |
| Deduplicating policy data; adding GPT-4's wrong solutions; keeping all ORM samples; label ratios 1:2 to 2:1 | No better on their validation set | CMU_MATH |
| bf16 on T4 via patched vLLM (attention and norms in fp32) | Best validation score, but unstable and never above 25 public | after exams |
| Code output injected into generation by a logits processor | Could not match the older pipeline in time | after exams |
| More than about 50 generations per problem | Validation plateau (helped stability only) | after exams (interview) |
| Penalising only 0 instead of all small numbers | One problem fewer (20 vs 21) | after exams |
| More than 3 code-revision rounds; text answers when the code output was invalid | Worse output; almost always wrong (writeup) | codeinter |
| Full attempts on `[asy]` geometry | Rarely solved | codeinter |

Most failed ideas squeezed inference; the one large idea that worked late (Numina's KTO, 27 on public) was about training, and even the best inference-side engineering in the top five, after exams' scoring rule, is credited with one problem.

## Lessons that transfer

1. **Put the tool in the loop.** Prose-only reasoning took Numina's model to 8 of 50 on public, single-program tool use to 16, multi-step tool-integrated reasoning to 27 (with KTO) and 29, on the same base; offline, tools plus Numina's data lift MATH from 51.7% to 68.2% at 7B. (Numina writeup, HF blog, technical report.)
2. **Change the data before you change the decoder.** The two teams that fine-tuned on GPT-4 generated solutions finished first and second; the three inference-only entries behind them scored 20 to 21. (Top-20 matrix.)
3. **Build validation you can trust and run it with several seeds.** With about 3 problems of seed noise, the public board cannot tell you whether a change worked; Numina's sets with 5 to 10 seeds got variance to 1 to 3 percent. (Numina, codeinter.)
4. **A learned verifier beats a head count, and the aggregation matters.** CMU's ORM doubled the policy's training-problem score from 2 to 4 of 10, and the geometric mean resists a single confident false positive. (CMU_MATH.)
5. **Cheap priors on wrong answers are free points.** Zero, tiny numbers and numbers copied from the statement are disproportionately wrong; down-weighting them was worth a problem to after exams. (after exams, CMU_MATH.)
6. **Decide about variance explicitly.** Numina fixed N and M; codeinter adapted to the clock. Both worked; leaving the budget to chance does not. (Numina, codeinter.)

### If you enter a competition like this

- Submit the strongest public notebook unchanged first: that is your noise floor, and rank 5 shows it can be 20 of 50.
- Build offline sets that match the hidden test's difficulty and answer format; run every change with at least 5 seeds.
- Generate tool-integrated training traces with the strongest model allowed and filter them by answer correctness.
- Prune traces whose code failed, force an answer on unfinished ones, down-weight 0, small and in-statement numbers.

The sequel raised every number: [AIMO Progress Prize 2](/blog/machine-learning/learn-from-kaggle/aimo-progress-prize-2-published-solutions) moved to harder problems and bigger hardware, and the [AIMO Progress Prize 3 post](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-3-solutions) follows the same stack onto H100s. The math thread continues with [Eedi's misconception retrieval](/blog/machine-learning/learn-from-kaggle/kaggle-eedi-mining-misconceptions-solutions) and the [MAP student-misunderstanding classifiers](/blog/machine-learning/learn-from-kaggle/kaggle-map-student-math-misunderstandings-solutions).

## References

Private ranks and scores come from the Kaggle leaderboard API (public scores are no longer exposed); methods come from each team's writeup, notebook, repository and the external pages listed here.

**Competition**

- [Overview](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize)
- [Final scores thread](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/516823)
- [Train vs LB score (Abdur Rafae)](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/499464)
- [Notebook scoring 20 without probing (Abdur Rafae)](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/495362)
- [Solutions to the 10 training problems (Chan Kha Vu)](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/490640)
- [Code tool plus voting prediction (Tong Hui Kang)](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/490691)
- [Would a 47/50 team hand over its solution? (Khoi Nguyen)](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/488441)
- [Forum post by Geremie Yeo](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/511414)
- [vLLM timeouts thread](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/515519)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Numina | [discussion](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/numina-numina-1st-place-solution) | [repo](https://github.com/project-numina/aimo-progress-prize) · [notebook](https://www.kaggle.com/code/lewtun/numina-1st-place-solution) | [HF blog](https://huggingface.co/blog/winning-aimo-progress-prize) · [report](https://github.com/project-numina/aimo-progress-prize/blob/main/report/numina_dataset.pdf) |
| 2nd | CMU_MATH | [discussion](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/cmu-math-2nd-place-solution-all-code-and-datasets-) | [repo](https://github.com/AIMO-CMU-MATH/CMU_MATH-AIMO) · [notebook](https://www.kaggle.com/code/edwardsun0909/aimo-2nd-place-solution) | [ML@CMU blog](https://blog.ml.cmu.edu/2024/07/29/cmu-math-teams-innovative-approach-secures-2nd-place-at-the-aimo-prize/) |
| 3rd | after exams | [discussion](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/after-exams-3rd-place-solution) | [notebook](https://www.kaggle.com/code/davidd2/3rd-place-solution-afterexams) · [vllm-bf16](https://github.com/RD211/vllm-bf16) | [interview](https://www.youtube.com/watch?v=r51fCc6qGgc) |
| 4th | codeinter | [discussion](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/codeinter-4th-place-solution) | [notebook](https://www.kaggle.com/code/winter2003/4th-dual-gpu-reasoning-and-comparing-answers) | none |
| 5th | Conor #2 | [comment](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/523125) | [notebook](https://www.kaggle.com/code/conormacamhlaoibh/aimo-fork-of-23-public-score) | none |
| 36th | The AI of Pi | [discussion](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/the-ai-of-pi-aimo-36th-place-solution) | [notebook](https://www.kaggle.com/code/indranilbhattacharya/aimo-2024-private-36th-place-solution/notebook) | none |
| 41st | HayatoFujihara | [discussion](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/hayatofujihara-41st-place-solution) | none | none |
| 50th | LeiZhou | [discussion](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/516909) | [majority vote](https://www.kaggle.com/code/zgzjnbzl/aimo-submit2-majorvote) · [reward-selected](https://www.kaggle.com/code/zgzjnbzl/aimo-submit1-rewardselected) | none |
| 53rd | MoriBob | [discussion](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/moribob-53rd-place-solution) | [notebook](https://www.kaggle.com/code/takeshimorimura/53th-place-solution-aimo-progress-prize-1) | none |
| 56th | Mccocoful | [discussion](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/516856) | none | none |
| 96th | Ichigo_E | [discussion](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/517137) | [notebook](https://www.kaggle.com/code/ichigoe/aimo-96th-place-solution) | none |
| 565th | ISAKA Tsuyoshi | [discussion](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/isaka-tsuyoshi-public-lb20-private-fail-write-up) | none | none |
| 755th | Yasser | [discussion](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/517303) | none | none |

**Code and earlier work**

- [Improved Code Interpretation (Abdur Rafae baseline)](https://www.kaggle.com/code/abdurrafae/improved-code-interpretation)
- [Numina SC-TIR notebook (repo)](https://github.com/project-numina/aimo-progress-prize/blob/main/kaggle-solution.ipynb)
- [Numina Stage 1 config](https://github.com/project-numina/aimo-progress-prize/blob/main/training/configs/stage-1-cot.yaml)
- [Numina Stage 2 config](https://github.com/project-numina/aimo-progress-prize/blob/main/training/configs/stage-2-tir.yaml)
- [Numina GPTQ script](https://github.com/project-numina/aimo-progress-prize/blob/main/training/quantization.py)
- [NuminaMath-CoT dataset](https://huggingface.co/datasets/AI-MO/NuminaMath-CoT)
- [NuminaMath-7B-TIR](https://huggingface.co/AI-MO/NuminaMath-7B-TIR)
- [NuminaMath-7B-TIR-GPTQ](https://huggingface.co/AI-MO/NuminaMath-7B-TIR-GPTQ)
- [aimo-validation-amc](https://huggingface.co/datasets/AI-MO/aimo-validation-amc)
- [aimo-validation-aime](https://huggingface.co/datasets/AI-MO/aimo-validation-aime)
- [aimo-validation-math-level-4](https://huggingface.co/datasets/AI-MO/aimo-validation-math-level-4)
- [aimo-validation-math-level-5](https://huggingface.co/datasets/AI-MO/aimo-validation-math-level-5)
- [CMU_MATH weight interpolation](https://github.com/AIMO-CMU-MATH/CMU_MATH-AIMO/blob/56e706fc64a97cf9b912b2424034b8bfe5f1d7a1/dataset_collect/interpolate.py#L5-L18)
- [CMU_MATH policy model](https://huggingface.co/AIMO-CMU-MATH/policy-model)
- [CMU_MATH reward model](https://huggingface.co/AIMO-CMU-MATH/reward-model)
- [after exams continuous-generation notebook](https://www.kaggle.com/code/davidd2/vllm-continous-generation-with-code-outputs)
- [Interview with Lewis Tunstall (TheSequence)](https://thesequence.substack.com/p/the-sequence-chat-lewis-tunstall)

**Papers**

- [ToRA (Gou et al., 2023)](https://arxiv.org/abs/2309.17452)
- [MuMath-Code (Yin et al., 2024)](https://arxiv.org/abs/2405.07551)
- [Easy-to-Hard Generalization (Sun et al., 2024)](https://arxiv.org/abs/2403.09472)
- [Inference Scaling Laws (Wu et al., 2024)](https://arxiv.org/abs/2408.00724)
- [Model soups (Wortsman et al., 2022)](https://arxiv.org/abs/2203.05482)

**Related posts on this blog**

- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [LLM Science Exam solutions](/blog/machine-learning/learn-from-kaggle/kaggle-llm-science-exam-solutions)
- [DeepSeekMath data pipeline and GRPO](/blog/machine-learning/frontier-models/deepseekmath-data-pipeline-and-grpo-origin)
- [vLLM deep dive](/blog/machine-learning/inference-frameworks/vllm-deep-dive)
- [Weight-only quantization, GPTQ and AWQ](/blog/machine-learning/edge-ai/llm-quantization-weight-only-gptq-awq)
- [Reward modeling from human preferences](/blog/machine-learning/reinforcement-learning/reward-modeling-from-human-preferences)
- [AIMO Progress Prize 2 solutions](/blog/machine-learning/learn-from-kaggle/aimo-progress-prize-2-published-solutions)
- [AIMO Progress Prize 3 solutions](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-3-solutions)
- [Eedi misconception retrieval](/blog/machine-learning/learn-from-kaggle/kaggle-eedi-mining-misconceptions-solutions)
- [MAP student-misunderstanding classifiers](/blog/machine-learning/learn-from-kaggle/kaggle-map-student-math-misunderstandings-solutions)
