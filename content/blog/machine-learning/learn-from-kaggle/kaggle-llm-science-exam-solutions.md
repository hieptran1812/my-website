---
title: "Kaggle LLM Science Exam: how the top 20 teams won with retrieval, not bigger models"
date: "2026-10-28"
publishDate: "2026-10-28"
description: "A synthesis of the top-20 writeups from Kaggle's 2023 LLM Science Exam: why every serious team built a Wikipedia RAG stack, how H2O fit five 7B readers and a 13B into nine hours with a KV-cache trick, and what a zero-training 70B baseline taught everyone."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "rag", "retrieval", "deberta", "lora", "reranking", "multiple-choice-qa", "faiss"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 68
---

> **TL;DR.** [Kaggle's LLM Science Exam](https://www.kaggle.com/competitions/kaggle-llm-science-exam) (July to October 2023, 2,664 teams, a USD 50,000 prize pool) asked an offline notebook to answer five-option science questions that GPT-3.5 had written from Wikipedia. The winner, Team H2O LLM Studio, scored 0.933 MAP@3 by spending almost all of its effort on **retrieval**: 30 to 60 million Wikipedia chunks, five embedding models, and a search engine that was just a matrix multiply on two GPUs. The reader was a fixed set of 7B and 13B models turned into binary classifiers; the same ensemble with no retrieved context scored only 0.815. All 17 top-20 teams that published a writeup ran RAG over Wikipedia. **The lesson:** when the questions were written from a corpus, finding the right paragraph is the model.

![The lever strip: of the five levers that decided Kaggle LLM competitions, Science Exam was won on retrieval](/imgs/blogs/kaggle-llm-science-exam-solutions-1.webp)

The strip above is the mental model for this series, introduced in [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work). Every Kaggle LLM competition from 2023 to 2026 was decided by one of five levers: data, retrieval, fitting more model into a fixed notebook, test-time compute, or understanding the metric better than everyone else. Science Exam is the cleanest retrieval story of the set, and the competition where the community learned, in public, that a 175B question-writer can be beaten by a 7B reader handed the right paragraph.

## The task in 60 seconds

The host framed the challenge as a size mismatch: "the largest models run on Kaggle are around 10 billion parameters, whereas gpt3.5 clocks in at 175 billion." GPT-3.5 wrote multiple-choice questions from Wikipedia snippets on scientific topics, easy questions were filtered out, and the question was whether a model ten times smaller could ace the test.

![The notebook budget: two T4 GPUs or one P100, a nine hour limit, no internet, 200 labelled questions against a hidden test of about 4,000 split 20/80 between the public and private leaderboards](/imgs/blogs/kaggle-llm-science-exam-solutions-2.webp)

Notice how small the labelled set is. The organisers gave out **200 labelled questions** (`prompt, A, B, C, D, E, answer`) against a hidden test of about 4,000 that "may be different in subject matter", with no generation details. Submissions were notebooks with internet off and at most nine hours of runtime; public external data and pre-trained models were allowed. Participants' posts put the hardware at two 16 GB T4s or one P100, and simjeg noted that 70B models "can't fit a T4 or a P100 GPU". The public leaderboard scored 20% of the test (about 800 questions), the private one the rest.

![An illustrative question in the style of the dataset: a sentence from the Wikipedia article on the Droste effect becomes a prompt with one correct option and four plausible distractors](/imgs/blogs/kaggle-llm-science-exam-solutions-3.webp)

The sample above is invented for illustration, not a real test row, but it has the right shape: one Wikipedia sentence turned inside out, plus four distractors GPT-3.5 found plausible. We borrowed the page from the 14th-place writeup, which traced real questions to Wikipedia science *categories* that include oddly non-scientific pages such as "Droste effect" in Category:Symmetry.

## The metric: MAP@3, worked on four questions

You submit up to three ranked guesses per question:

$$
\text{MAP@3} = \frac{1}{U}\sum_{u=1}^{U}\ \sum_{k=1}^{\min(n,3)} P(k)\,\text{rel}(k)
$$

$U$ is the number of questions, $n$ the number of guesses, $P(k)$ the precision at cutoff $k$, and $\text{rel}(k)$ is 1 if the guess at rank $k$ is correct; repeats after the first hit are ignored. With one correct answer per question, the formula collapses to one over the rank of the correct guess, or zero.

![MAP@3 on a toy set of four questions: correct at rank 1 scores 1, at rank 2 scores one half, at rank 3 one third, and missing the top three scores zero, for a mean of 0.458](/imgs/blogs/kaggle-llm-science-exam-solutions-4.webp)

The four toy questions score 1.000, 0.500, 0.333 and 0.000, so the mean is ${1.833 / 4 = 0.458}$. Two consequences followed. A model only needs to *rank* five options, so any scorer that outputs one number per option works, including a binary "is this option correct?" classifier. And the second and third slots are cheap insurance: moving a correct answer from rank 4 to rank 3 is worth a third of a question, which rewards calibrated probabilities over hard decisions.

## What made it hard

**The labelled data was useless as validation.** Once teams added retrieval, the 200 samples saturated: H2O and 7th place both report about 0.99 on them. The teams that kept improving built harder held-out sets: H2O used 6,000 STEM questions from a public dataset, 4th place drew 2,000 rows from the open datasets, and 5th place validated on 1,000 of their own GPT-3.5 questions that never touched training.

**The knowledge was not in the model.** steubk's ablation from 19th place shows the size of the gap: a DeBERTa with no context scored 0.805 private, and with retrieved context 0.884. That jump of 0.079 is almost five times the spread of the whole top 20.

**Nine hours, small GPUs, no internet.** Every byte of Wikipedia had to be uploaded as a dataset and searched inside the notebook. H2O's final notebook attached 2.46 TB of input data (some of it unused model weights) and fit "precisely" in nine hours. Running a 70B model at all meant streaming it layer by layer through one GPU, a trick simjeg published mid-competition.

**The corpus lied about numbers.** Public Wikipedia parsers silently drop values rendered by Lua templates, which in science articles are often the numbers. A question about a constant could retrieve the right paragraph with the answer missing. Several top teams found this independently.

![Why teams re-parsed Wikipedia, illustrated: a common parser drops the template-rendered number from a sentence, so the retrieved paragraph no longer contains the answer; H2O, Podpall, ChattyKids, Sadge and the 82nd-place team each fixed it a different way](/imgs/blogs/kaggle-llm-science-exam-solutions-17.webp)

## The top-20 scorecard

Ranks and scores come from Kaggle's leaderboard API. A team that sat 10th was disqualified after the deadline for an illegal team merge, so several writeup titles are one place too high (kami's says "10th(11th)", chicm's "12th" for rank 11). The table cites the API rank.

| Rank | Team | Private | Public → private | Source |
|---|---|---|---|---|
| 1 | Team H2O LLM Studio | 0.933208 | 1 → 1 | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446422) |
| 2 | lytic | 0.931853 | 6 → 2 | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/448256) |
| 3 | Podpall | 0.928415 | 10 → 3 | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446358) |
| 4 | Preferred Scantron | 0.927633 | 4 → 4 | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446307) |
| 5 | Preferred ChattyKids | 0.926279 | 14 → 5 | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446293) |
| 6 | RAG to riches | 0.925914 | 7 → 6 | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/447647) |
| 7 | days | 0.925184 | 5 → 7 | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/447155) |
| 8 | TT | 0.924507 | 13 → 8 | no writeup |
| 9 | SUSTech BDI | 0.923205 | 19 → 9 | no writeup |
| 10 | kami | 0.922215 | 16 → 10 | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446248) |
| 11 | ScienceGPT | 0.921329 | 20 → 11 | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446660) |
| 12 | kaggle is few shot learner | 0.921329 | 2 → 12 | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446301) |
| 13 | kurupical | 0.921121 | 15 → 13 | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446231) |
| 14 | Maxim Tsygankov | 0.920495 | 47 → 14 | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446484) |
| 15 | Life is full of surprise | 0.920183 | 3 → 15 | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446816) |
| 16 | CSP | 0.918672 | 100 → 16 | no writeup |
| 17 | Sadge | 0.918620 | 9 → 17 | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446242) |
| 18 | Chan Kha Vu | 0.918203 | 8 → 18 | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446261) |
| 19 | steubk | 0.917838 | 25 → 19 | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446395) |
| 20 | SkyFish Up Up | 0.916901 | 17 → 20 | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/448114) |

Ranks 11 and 12 tied exactly; the API order is kept. The top 20 span 0.0163 MAP, about 52 question-equivalents on roughly 3,200 private questions, and first and second are separated by 0.00136, about four.

## The top-20 landscape

Seventeen of the twenty teams published a writeup. Coding each for what it says, unknowns as question marks:

![Technique matrix for the top 20 teams: rows are techniques, columns are private ranks 1 to 20, with ranks 8, 9 and 16 greyed out as having no writeup; RAG over Wikipedia is used by all 17 teams with writeups, while LLM readers and confidence cascades cluster in the top seven](/imgs/blogs/kaggle-llm-science-exam-solutions-5.webp)

**Table stakes.** All 17 ran RAG over Wikipedia, and at least 16 fused several retrieval variants late (3rd place does not say). Fifteen used dense retrieval and 11 a sparse retriever (BM25, TF-IDF or Elasticsearch). Fifteen read with DeBERTa-v3-large; only 1st and 5th used LLM readers alone. Eight say they built a validation set harder than the given 200.

**What separated the top seven from ranks 10 to 20:**

1. **An LLM reader.** Six teams fine-tuned a 7B to 13B reader (1, 2, 5, 6, 7, 11), all in the top 11. Four ran a 70B on a Kaggle GPU (3, 5, 6, 19). The 4th-place team is the DeBERTa-only exception in the top seven, compensating with Elasticsearch and 1,280-token contexts.
2. **A confidence cascade.** All five teams that ran a cheap reader on everything and a big one only on uncertain questions (2, 3, 5, 6, 7) finished in the top seven. That is how a 70B fits in nine hours.
3. **A trained reranker or retriever** (2, 3, 6, 14, 15). Podpall's ablation puts his tuned reranker at 0.017 MAP, about the width of the whole top 20.

**Where the writeups contradict each other:**

| Question | One side | Other side |
|---|---|---|
| Train on the true source context? | 1st: worse than noisy RAG context | 11th: no gain; 18th: "training on worse context gives better models" (+0.005). No dissent. |
| Compress the vector index? | 18th: IVF256 + PQ96 under 6 GB scored 0.891 LB alone; 10th used IVFPQ | 12th: compression "resulted in low accuracy"; 17th kept 150 GB flat |
| Generate your own questions? | 14th trained only on 750k own questions; 6th, 12th, 18th used GPT data | 13th: own ChatGPT questions decreased the score |
| Fine-tune the embedder? | 15th: SimCSE +0.015, hard negatives +0.005; 14th: e5 passage accuracy 71% to 85%; 6th: 0.829 to 0.841 | 5th: no gain on local validation, never submitted; 1st: nothing better "quickly" |
| Neural reranker? | 3rd: tuned cross-encoder +0.017 | 12th: TF-IDF beat an untuned `bge-reranker-large`; 18th: LambdaRank GBDT lost to raw embedding score |
| Combine contexts by max or mean? | 10th, 12th, 17th: max | 1st: max "usually clearly worse on our local CV"; 10th: mean was better with only four contexts |
| Option-order TTA? | 5th: "remained effective to the end" | 1st: "shaky", never beat the binary head |

The reranker split looks like a training-data question, which Podpall's writeup makes explicit: a reranker needs hard negatives from your own index. The embedder split looks the same: the teams that gained trained on in-domain pairs with hard negatives. The max-or-mean split depends on how many contexts you have and how confident your reader is when it is wrong.

## The winning solution: Team H2O LLM Studio

Psi (Philipp Singer), Yauhen Babakhin and Pascal Pfeiffer were first on the public board at the end and first on the private board, with 0.940907 public and 0.933208 private from 435 submissions. They published more than any other top team: a long [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446422) by Pascal with more than fifty author replies underneath, a [short summary](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446240) by Psi, the [winning inference notebook](https://www.kaggle.com/code/ybabakhin/1st-place-team-h2o-llm-studio), a [single-model notebook](https://www.kaggle.com/code/ybabakhin/1st-place-single-model-inference), and the training code, merged into H2O LLM Studio as [PR #449](https://github.com/h2oai/h2o-llmstudio/pull/449), "Causal Classification Problem Type". Psi also gave a 20-minute talk a month later, [Mastering classification and regression with LLMs](https://h2o.ai/resources/video/mastering-classification-and-regression-with-llms/) ([slides](https://www.slideshare.net/0xdata/kgm-mastering-classification-and-regression-with-llms-insights-from-kaggle-competitions)), which uses this competition as its headline example but adds no new numbers. Everything below is reconstructed from those six sources; where they disagree, the code wins.

The arc of their competition is short to tell. Plain classification without context hit a ceiling early. Their first retrieval submission, with the tiny `all-MiniLM-L6-v2`, was "much better than all our previous non-context models". From then on they mostly improved retrieval and kept the reader roughly fixed. They had a 0.930 private submission about 30 days before the end, and Psi wrote that grinding from 0.93x to 0.940 public "took us several weeks". He also noted a ceiling below 1.0: GPT-3.5 mislabelled some of its own answers.

![Team H2O's pipeline: a re-chunked cirrussearch Wikipedia of 30 to 60 million chunks, five embedding models, search as a GPU matrix multiply, a different context per reader, and five 7B plus one 13B binary readers ranking the options](/imgs/blogs/kaggle-llm-science-exam-solutions-6.webp)

### What the context is worth: the team's own ablation

The team never published a per-component table, but three numbers in the thread add up to one. Psi reran the whole final ensemble with no retrieved context at all and posted the screenshot: **0.815 private, 0.826 public**. The same ensemble with context scored 0.933 private. And the single-model notebook, one `Mistral-7B-OpenOrca` reader fed by two retrievals, scored **0.932 private** (0.930 public).

![Team H2O's ablation from three published runs: six readers without retrieved context score 0.815 private, one Mistral-7B-OpenOrca reader with two retrievals scores 0.932, and six readers with context 0.933, so context is worth about 0.117 and five more readers about 0.001](/imgs/blogs/kaggle-llm-science-exam-solutions-30.webp)

Read the chart as a budget. Retrieval is worth **0.117** MAP@3, about 375 private questions. The five extra readers are worth **0.001**, about three. Pascal put it the same way in words: RAG gave "a huge boost (maybe ~0.1)", an LLM reader over DeBERTa "around the order of ~0.01", and the rest (head architectures, embedders, chunking, cirrussearch for numbers) "impacted the score, too". The ensemble earned its keep as insurance rather than as gain: the selected submission was also their best on a 6,000-question local set, so the blend bought stability on a 0.001 margin that later turned out to matter, since second place finished 0.00136 behind.

### Retrieval: a search engine that is just a matmul

**Corpus.** They started from a public Wikipedia embedding set, rebuilt it from a newer snapshot and joined very short paragraphs (subtitles) to the next one. Then they found the problem every top team found: public parsers do not expand Lua templates, which in science articles hold the numbers. They switched to the **cirrussearch** dump of 2023-07-01, which stores the rendered text but has no newlines, so they merged sentences into chunks of **256, 512 or 1,024 characters** without breaking a sentence. "As a standalone wikipedia corpus, the cirrussearch wiki with a target length of 512 characters was best for us." Their dumps held **30 to 60 million chunks**. Filtering to science articles "never achieved a significant improvement on public leaderboard", so they kept the whole encyclopedia.

**Embedders.** They tried "the majority all models from the top-20 list on MTEB", ending with "a local choice of about 300 combinations of Retrieval + LLM models + different Wikipedia dumps". The final contexts came from `e5-base-v2`, `e5-large-v2`, `gte-base`, `gte-large` and `bge-large-en` (v1, not v1.5), with each chunk encoded as `title + chunk`. "e5 worked best for us." The question was encoded two ways: once as `"{prompt} {A}, {B}, {C}, {D}, {E}"` and once per option as `"{prompt} {option}"`, with the per-option variant used for one of the six final runs (bge-large on cirrus, top 25 hits deduplicated to five). Fine-tuning the retrievers was tried briefly: "couldn't get anything better quickly".

**Search.** No FAISS. Each corpus was embedded ahead of time into roughly 1 GB arrays, each stored next to its text. At inference the notebook loads one array at a time, multiplies it against all test-question embeddings on the GPU (`torch.mm` in fp16), and keeps a running global top-k; two threads drive the two T4s in parallel, which "make[s] it twice faster". Pascal put retrieval at "about 30 minutes per embedding model and corpus", about a third of the final runtime, with the readers taking the other two thirds. With about 4,000 queries, exact brute force over 60 million rows costs one pass over the data, which an approximate index cannot beat on recall. For the general pipeline, see [how to build an effective RAG system](/blog/machine-learning/large-language-model/how-to-build-effective-rag-system).

**Context order.** Train with 3 chunks, infer with 5, at a 1,024-token cap for context plus question (one of the six final runs infers with 3). The thread holds a detail the main writeup skips. Reversing the context order at inference "dropped the score quite a bit"; asked whether they then trained with the reversed order too, so the best chunk sits next to the question, Pascal answered "Yes, we did exactly this after we saw this behaviour". The shipped prompt lists `Context 4` first and `Context 0`, the best hit, last.

![Team H2O's prompt layout: five retrieved chunks listed from the lowest ranked at the top to the best ranked directly above the question, then five short option suffixes; reversing the order only at inference dropped the score, so the team trained in the reversed order too](/imgs/blogs/kaggle-llm-science-exam-solutions-32.webp)

**Why it worked.** Psi's explanation: "Decoder models are more prone to position in the prompt... a higher focus on what comes last." A reader trained on ranked context learns the retriever's ranking as a feature, so the order you train with is the order you must infer with, and it pays to put the best evidence where a causal model looks hardest.

### The reader: an LLM as a binary classifier

Training data was the public synthetic question sets: "just using the early data shared from @radek1... or generating similar one yourself does the job quite well", and "adding more data wasn't helpful". Training contexts came from their own noisy RAG, because "training on the true context the question was generated on, was a bit worse".

The model was **binary**: one sample per (question, option), output P(correct), rank the five by probability. That makes it independent of option order and removes the positional bias of a multiple-choice head. LoRA went on all linear layers, a classification head read the **final next-token logits over the full vocabulary**, the head got a lower learning rate than the LoRA weights, and training ran one epoch with cosine decay and BCE, keeping the last checkpoint. The LoRA rank and the learning rates were never published; the PR's defaults (1e-4, and 1e-5 for the head) are LLM Studio defaults, not the team's values. Backbones that worked were `Llama-2-7b`, `Mistral-7B-v0.1`, `xgen-7b-8k-base` and `Llama-2-13b`; bigger models "were not useful", and DeBERTa was "~0.01 worse for us on LB while not being faster if caching was used" and "not even helpful in ensemble". The shipped single model is `Mistral-7B-OpenOrca`, a fine-tune of Mistral-7B-v0.1. For LoRA failure modes, see [debugging LoRA and PEFT](/blog/machine-learning/debugging-training/debugging-lora-and-peft).

Here is the core of the training code as merged into LLM Studio ([`text_causal_classification_modeling_model.py`, lines 77 to 90](https://github.com/h2oai/h2o-llmstudio/blob/08475e3bbdbf247efdb37be2320da66b5ec74d80/llm_studio/src/models/text_causal_classification_modeling_model.py#L77-L90), Apache-2.0):

```python
        output = self.backbone(
            input_ids=batch["prompt_input_ids"],
            attention_mask=batch["prompt_attention_mask"],
        )

        output.logits = self.classification_head(output[0][:, -1].float())

        if "labels" in batch:
            loss = self.loss_fn(
                output.logits, batch["class_label"].unsqueeze(1).float()
            )
            outputs["loss"] = loss

        outputs["logits"] = output.logits
```

Line by line: the backbone is an ordinary causal LM (with LoRA adapters), run on the whole prompt. `output[0]` is its logits tensor, shape (batch, tokens, vocab), so `output[0][:, -1]` is the **next-token distribution at the last position**, a 32,000-wide vector for Llama or Mistral. The head, defined a few lines earlier as `nn.Linear(vocab_size, num_classes, bias=False)`, maps that vector to one number; `.float()` keeps the head in fp32 while the backbone runs in half precision. The loss is BCE against a 0/1 label for "this option is correct". The design choice worth noticing is reading the head off the **vocabulary logits** rather than the last hidden state: the pretrained LM head already turns the hidden state into "what word comes next", and words like "yes", "correct" or the answer's own tokens are a ready-made feature set for a linear probe. The PR holds only this plain head; the cross-option head and the cache reuse below live in the Kaggle notebooks.

### The KV-cache trick

A binary formulation costs five passes per question, each re-reading a long context. H2O avoided that.

![The KV-cache trick: the context and question are encoded once and their keys and values cached; the five options are run as a batch of five short sequences that reuse that cache, each producing a probability](/imgs/blogs/kaggle-llm-science-exam-solutions-7.webp)

They ran `"{context}\n###\nQuestion: {question}\n###\n"` once, kept `past_key_values`, expanded the cache to a batch of five with `.expand(5, -1, -1, -1)`, and ran the five suffixes `"Answer: {answer}\n###\nIs this answer correct? "` against it, taking each suffix's last-token logits. With an illustrative 1,000-token context and 20-token options, the naive approach processes ${5 \times 1{,}020 = 5{,}100}$ tokens per question and the cached one ${1{,}000 + 5 \times 20 = 1{,}100}$, about 4.6 times fewer. Pascal's claim that "with caching, the inference is quicker for a 7B autoregressive model than for the much smaller deberta" was later softened to "in the same ballpark", which is still remarkable for a model 16 times larger. It is [prefix caching](/blog/machine-learning/model-serving/prefix-caching-and-radixattention) applied inside one question; the [KV cache post](/blog/machine-learning/large-language-model/kv-cache) covers the mechanics. Psi: "no we use our own code, you can do this out of box in HF". A toy version with a real model, ours rather than the team's:

```python
# Illustrative toy: score 5 options against one cached prefix.
# Not Team H2O's code; the head and prompt format are simplified stand-ins.
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.1")
lm = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-v0.1",
                                          torch_dtype=torch.float16, device_map="auto")
head = torch.nn.Linear(2 * lm.config.vocab_size, 1).half().to(lm.device)  # trained jointly with LoRA

@torch.no_grad()
def score_options(context: str, question: str, options: list[str]) -> torch.Tensor:
    prefix = tok(f"{context}\n###\nQuestion: {question}\n###\n", return_tensors="pt").to(lm.device)
    pkv = lm(**prefix, use_cache=True).past_key_values          # encoded once
    opts = tok([f"Answer: {o}\n###\nIs this answer correct? " for o in options],
               return_tensors="pt", padding=True, add_special_tokens=False).to(lm.device)
    n = len(options)
    pkv5 = tuple((k.expand(n, -1, -1, -1), v.expand(n, -1, -1, -1)) for k, v in pkv)
    mask = torch.cat([prefix.attention_mask.expand(n, -1), opts.attention_mask], dim=1)
    logits = lm(input_ids=opts.input_ids, attention_mask=mask, past_key_values=pkv5).logits
    last = opts.attention_mask.sum(1) - 1
    pooled = logits[torch.arange(n), last]                       # (5, V) next-token logits
    others = (pooled.sum(0, keepdim=True) - pooled) / (n - 1)    # mean of the other four
    return torch.sigmoid(head(torch.cat([pooled, others], dim=1))).squeeze(-1)
```

### The cross-option head

A binary model sees one option at a time, which throws away a strong signal: how this option compares with its siblings. A multiple-choice head gets that signal but pays for it with order sensitivity. H2O's answer was to give the binary head a second input, the **mean of the other four options' logits**. Here is the inference code from the [single-model notebook](https://www.kaggle.com/code/ybabakhin/1st-place-single-model-inference) (`inference.py`, Kaggle notebook, Apache-2.0):

```python
        if (idx + 1) % 5 == 0:
            with torch.no_grad():
                pooled = torch.cat(pooled)

                new_poolings = []

                indexes = np.arange(0, 5)
                for jj in indexes:
                    other_embeddings = pooled[
                        [jjj for jjj in indexes if jjj != jj]
                    ]
                    new_poolings.append(
                        torch.cat(
                            [pooled[jj], torch.mean(other_embeddings, dim=0)]
                        )
                    )

                new_poolings = torch.stack(new_poolings)

                logits = head(new_poolings)
                logits = logits[:, 0]
```

Line by line: `pooled` collects, for each of the five options, the full-vocabulary logits at that option's last real token, computed in one batch on the shared cache. Once all five are in (`(idx + 1) % 5 == 0`), the loop builds for each option `jj` a vector twice the vocabulary wide: its own logits, then the mean of the four others. The head is a single `nn.Linear(2 * vocab, 1, bias=False)`, so it can learn "this option scores high in absolute terms and higher than its siblings". Because a mean does not care about order, shuffling the options changes nothing.

![The cross-option head on one question: each option's last-token vocabulary logits are concatenated with the mean of the other four options' logits, passed through one linear layer, and squashed to a probability; the order-free mean removes positional bias](/imgs/blogs/kaggle-llm-science-exam-solutions-20.webp)

Psi on the alternatives: "It is not really a double head, but rather concatenation input for a single head"; they also tried "current logits - average logits", max, attention-based pooling and absolute values, and "average was a good balance between potential overfit and performance". It "boosted CV and LB and worked well when blended with the simpler approach": five of the six final runs use this head, the 13B uses the plain one. Multiclass heads were the road not taken: option order had a huge impact, and "even with a 120 TTA, the scores were not really better than binary classification". Early on, *without* context, multiclass beat binary; retrieval flipped that.

A runnable numpy toy of the two inference ideas (ours, not the team's): the sharded matmul search returns exactly the brute-force top-k, and the cross-option head is invariant to shuffling the options.

```python
# Toy of Team H2O's two inference ideas, numpy only (our code, not the team's).
import numpy as np

rng = np.random.default_rng(0)
N, D, Q, K, SHARD = 200_000, 64, 8, 5, 30_000
corpus = rng.standard_normal((N, D)).astype(np.float32)
corpus /= np.linalg.norm(corpus, axis=1, keepdims=True)
src = rng.choice(N, Q, replace=False)               # each query paraphrases one chunk
queries = corpus[src] + 0.6 * rng.standard_normal((Q, D)).astype(np.float32) / np.sqrt(D)
queries /= np.linalg.norm(queries, axis=1, keepdims=True)

best_s = np.full((Q, K), -np.inf, dtype=np.float32); best_i = np.full((Q, K), -1)
for start in range(0, N, SHARD):                    # one shard in memory at a time
    s = queries @ corpus[start:start + SHARD].T     # (Q, shard) cosine scores
    top = np.argpartition(-s, K, axis=1)[:, :K]
    ms = np.concatenate([best_s, np.take_along_axis(s, top, 1)], 1)
    mi = np.concatenate([best_i, top + start], 1)
    keep = np.argsort(-ms, axis=1)[:, :K]           # running global top-k
    best_s, best_i = np.take_along_axis(ms, keep, 1), np.take_along_axis(mi, keep, 1)
full = np.argsort(-(queries @ corpus.T), axis=1)[:, :K]
print("sharded top-k == brute-force top-k:", bool((best_i == full).all()))
print("source chunk at rank 1 for", int((best_i[:, 0] == src).sum()), "of", Q, "queries")

logits = np.array([[0.1, 2.0, 0.3, 0.0, 0.2, 0.1], [2.5, 0.1, 0.2, 0.1, 0.0, 1.9],
                   [0.4, 1.1, 0.9, 0.2, 0.1, 0.3], [0.0, 0.2, 0.1, 1.8, 0.4, 0.0],
                   [0.3, 0.9, 0.2, 0.1, 1.2, 0.2]])  # 5 options x a 6-word "vocab"
w = np.array([1.0, -0.4, 0.2, -0.6, -0.2, 0.8, -0.5, 0.1, -0.1, 0.3, 0.1, -0.4])
def head(L):
    f = np.stack([np.concatenate([L[j], np.delete(L, j, 0).mean(0)]) for j in range(5)])
    return 1 / (1 + np.exp(-(f @ w)))
p = head(logits)
print("P(correct):", np.round(p, 3), "-> submit", " ".join("ABCDE"[j] for j in np.argsort(-p)[:3]))
p2 = head(logits[[3, 0, 4, 1, 2]])                  # shuffle the options
print("same scores after shuffling the options:", bool(np.allclose(np.sort(p), np.sort(p2))))
print("tokens per question, naive:", 5 * 1020, " cached:", 1000 + 5 * 20)
```

```console
$ python3 -I h2o_toy.py
sharded top-k == brute-force top-k: True
source chunk at rank 1 for 8 of 8 queries
P(correct): [0.267 0.983 0.478 0.148 0.368] -> submit B C E
same scores after shuffling the options: True
tokens per question, naive: 5100  cached: 1100
```

### Fitting it into nine hours

The final submission ran **five 7B models and one 13B** (the 13B in 8-bit), drawing on five distinct (Wikipedia version, embedder, top-k) retrieval setups across six runs, and averaged their softmaxed scores. Max blending was tried and was "usually clearly worse on our local CV". Each 7B took "around 1hr for 5 chunk context with 1k max_len and another 1k max_len for answers"; the notebook fits "precisely into 9-hour runtime" and its input panel reads **2.46 TB**, a figure Psi said "also include[s] unused model weights etc., so realistically it is a bit less". They got there by attaching kernel outputs (20 GB each) as inputs, and "barely had any failed submits".

The winning notebook prints the local score of each run, which is the closest thing to a per-model ablation the team released (metric unlabelled; local MAP@3 on their validation set is the natural reading):

![Local validation scores of the six runs in Team H2O's final blend: the two runs that share the cirrus dump and e5-large retrieval but use different readers score 0.919 and 0.927, spanning the whole range, and the other four sit between 0.925 and 0.927](/imgs/blogs/kaggle-llm-science-exam-solutions-31.webp)

The spread between the best and worst run is 0.007, and the weakest local run is the Mistral-7B-OpenOrca reader, which, given a second retrieval, scored 0.932 private in the single-model notebook. Two lessons sit in that. Retrieval variants (dump, chunk size, embedder, top-k, query form) are an important axis of diversity, so "the ensemble" fuses five retrieval pipelines as well as six readers. Readers matter too: the two runs that share one retrieval setup already span the full 0.007. And a local set of 6,000 questions still ranks runs only to within a few thousandths, which is why the team trusted it for submission selection and not for fine model choice.

**What they tried that did not work:** training on the true source context; science-only corpus filtering; retriever fine-tuning; multiclass heads with up to 120-fold option-order TTA; larger readers; DeBERTa in the blend; max blending.

**Assessment.** The real source of the win is the retrieval corpus, carrying about 0.12 of MAP against 0.01 for the choice of reader and 0.001 for the ensemble. The cirrussearch switch (numbers survive) and the brute-force matmul (no recall lost to an approximate index) are both cheap and transfer to any batch RAG system. The next two teams made different choices: lytic used BM25 over a standard dump, while Podpall also searched exactly by brute force, but over a parser he had patched himself and with two tiny embedders. The binary head with a shared KV cache is the most reusable modelling idea in the competition: it turns any causal LM into an order-free scorer at roughly the cost of one forward pass, and its plain-head form is now a stock problem type in LLM Studio. What is fragile is the margin: 0.00136 over second place is four questions, so the specific ranking of first and second is close to noise, while the gap between "retrieval-first" and "model-first" teams is not.

## Second and third place

### 2nd: lytic (ivan, solo), the encoder-first stack

lytic (Kaggle `sorokin`) published a [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/448256) with an ablation table and the full inference notebook, [`llm-xgboost-abc`](https://www.kaggle.com/code/sorokin/llm-xgboost-abc?scriptVersionId=145958932), plus the trained models as Kaggle datasets; no GitHub repo, blog or talk exists. The solution was "mostly based on Deberta type models and only half of the test questions are handled by Mistral LLM". The notebook shows how the pieces really fit.

**Retrieval.** The knowledge base is the Hugging Face `graelo/wikipedia` 20230601 snapshot, split with spaCy into sentences and grouped into overlapping chunks of at least about 1,000 characters, indexed with pyserini's Lucene BM25 at default parameters. The index is 23 GB, and the 200 × 5 queries of the training set take about five minutes. Each (question, option) pair is its own query, `prompt + "\n" + option`, and returns **k = 8** chunks.

**A reranker that chooses the context, not the answer.** A `deberta-v3-base` is built as a multiple-choice model whose "choices" are the eight chunks; it picks the best context for a given (question, option) pair. Labels come from a teacher: for each correct pair, an early `deberta-v3-large` reader scored a few candidate contexts and the one that best supported the right answer became the "correct choice". Here is the scoring function (notebook cell 14, Kaggle notebook):

```python
@torch.no_grad()
def find_context(prompt, option, hits):
    scores1 = []
    texts = []
    for h in hits:
        doc = searcher.doc(h.docid)
        raw = json.loads(doc.raw())
        title = raw["title"].strip()
        text = raw["text"].strip()
        scores1.append(h.score)
        texts.append(unicodedata.normalize("NFKC", f"{title}:\n{text}"))

    inputs = tokenizer(
        texts,
        [f"{prompt}[SEP]{option}"] * len(texts),
        padding=True,
        max_length=512,
        truncation="only_first",
        return_tensors="pt",
    )

    ranker.num_choices = len(texts)

    outputs = ranker(
        input_ids=inputs.input_ids.unsqueeze(0).to(DEVICE),
        attention_mask=inputs.attention_mask.unsqueeze(0).to(DEVICE),
    )

    logits = outputs.logits.flatten()
    scores1 = torch.tensor(scores1)
    scores2 = logits.softmax(dim=-1).cpu()
    scores = scores1 + scores2 * 100
```

Line by line: each BM25 hit is fetched, prefixed with its article title and NFKC-normalised. The eight chunks are paired with one `prompt[SEP]option` string and truncated from the chunk side (`only_first`), so the question is never cut. `ranker.num_choices = len(texts)` re-purposes the multiple-choice head: the eight chunks become one batch of eight "choices". The final score is the BM25 score plus **100 times** the reranker's softmax, which means the reranker decides unless it is unsure, in which case BM25 breaks the tie. The BM25 score, softmax and raw logit are all kept as features for the stacker.

**Readers and the stacker.** Two `deberta-v3-large` multiple-choice readers each read every option paired with *its own* reranked context. A masked LM handles a specific failure: options that are long and differ by a few words. Options are aligned pairwise by edit distance, the differing tokens masked, and the MLM's probability of the original tokens becomes the score; the gate in the code fires only when every option has at least 10 tokens and the mean pairwise edit distance is at most 5, and fuses 0.4 DeBERTa with 0.6 MLM.

![lytic's masked-LM check on two near-identical options: the single differing word is masked, the probability the masked LM gives each original word decides between them, and that vote is fused at 0.6 with 0.4 from DeBERTa](/imgs/blogs/kaggle-llm-science-exam-solutions-33.webp)

An XGBoost ranker then stacks the features (BM25, reranker softmax and logit, both DeBERTa logits, and a "None of the above" flag) with `objective="rank:ndcg"`, top-3 pair sampling and only 100 trees at learning rate 0.001. It was trained on precomputed features of the open validation sets (SciQ, OpenBookQA, ARC-Challenge, the competition's 200), plus a detail the writeup does not mention: **test-time pseudo-labels**, the most confident three quarters of the test questions with their current argmax as target.

**The cascade.** The least confident questions go to `Mistral-7B-Instruct-v0.1`, loaded in 4-bit NF4 with a LoRA adapter (r=16, alpha 16, dropout 0.1, all attention and MLP projections) and a multiple-choice head, reading every distinct context up to 8,192 tokens. The writeup says "half"; the code takes the least confident **4/7, about 57%** (`argsort()[:4 * len(df) // 7]`). A second XGBoost ranker adds the Mistral logit and is fused 0.7 against 0.3.

![lytic's ablation staircase: one context and two DeBERTa readers at 0.9098, eight contexts plus a context reranker at 0.9161, XGBRanker and masked LM roughly flat, then the Mistral-7B reader jumps to 0.9315](/imgs/blogs/kaggle-llm-science-exam-solutions-9.webp)

His ablation, verbatim (private / public): k=1 with two DeBERTa readers **0.909763 / 0.907823**; k=8 plus the reranker **0.916119 / 0.907823**; plus XGBRanker **0.915963 / 0.909904**; plus MLM **0.915546 / 0.911568**; plus the Mistral reader **0.931489 / 0.931543**. Three readings. The first step moves two things at once (k from 1 to 8 *and* the reranker), so its +0.0064 private belongs to "more candidates, chosen well" jointly. XGBoost and the MLM are slightly negative on private (−0.0002 and −0.0004) and positive on public, which is what tuning noise on 800 questions looks like. And the Mistral step, **+0.0159 private**, is the largest in the table: the clearest measurement anyone published of what a 7B LLM reader adds over a strong DeBERTa stack. The final ablation row is a different submission from his official 0.931853.

Training data was nine public sets, 100,474 rows (Radek's 39,249, Deotte's MMLU set 17,433, SciQ 13,679, QASC 9,060, ARC 7,787, OpenBookQA 5,957 and three smaller community sets), mixed across four- and five-option sets by rescaling the loss by `num_labels / num_choices`. The training logs shipped with his [Mistral adapter dataset](https://www.kaggle.com/datasets/sorokin/mistral-7b-instruct-v0-1-ctx7-v4) show the Mistral adapter trained one epoch, peaking around lr 1e-4 and ending at 0.978 MAP@3 on the competition's 200 rows. Two experiments failed: focal loss for the DeBERTa multiple-choice head and removing the causal mask from Llama attention.

**The None-of-the-above probe.** Replacing every correct answer in his validation sets with "None of the above" dropped MAP@3 from **0.9 to 0.3**: readers pick the most plausible option rather than verifying it. He probed the test set at about 5% such questions and added the flag and extra training examples to the stacker.

**Assessment.** lytic's own conclusion is that "the key components of this solution are the full Wikipedia index and XGBRanker on top of different models", but his table says the Mistral reader carried the most. The supervised context reranker is the transferable idea: it turns "which chunk should the reader see?" into a learned decision with a teacher's labels, which beats unsupervised fusion when there are many plausible chunks. The XGBoost stacker with test-time pseudo-labels is clever and probably neutral; the cost was complexity. Against H2O, lytic shows that a mostly-encoder stack with a 7B on the hard 57% lands within 0.0014 of five LLM readers on every question.

### 3rd: Podpall (Pavel Podberezko, solo), where the reranker is the model

Podpall's [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446358) comes with two notebooks, [reranker training](https://www.kaggle.com/code/podpall/3rd-place-reranker-training) and [full inference](https://www.kaggle.com/code/podpall/3rd-place-full-inference), and two ablation tables. No repo or blog exists.

**Retrieval.** He processed the 2023-07-20 dump with a modified `wikiextractor` that stops deleting numbers, split articles into passages by newline with article and section titles prepended, and got about **112 million passages**. He searched them in a single stage at the passage level, because a two-stage search (article, then sentence) can miss a passage whose article opening never mentions the entity. Two tiny 384-dimension embedders, `all-MiniLM-L6-v2` and `bge-small-en-v1.5`, produced **80 GB** of fp16 embeddings each; search is exact dot products per million-passage chunk on two GPUs, the two retrievers averaged 0.5/0.5, top 500 passages per question. No FAISS at inference, because FAISS caps returned neighbours at 2,048 and he needed scores for every passage to fuse two retrievers.

**The reranker.** The base is `ibm/re2g-reranker-nq`, a BERT-base cross-encoder already trained for reranking on Natural Questions, which "immediately improved my scores even without fine-tuning". To fine-tune it he needed labels, and he made them with BLEU (reranker notebook, cell 13):

```python
def build_df_for_reranker(df_70k, id2text, indices, bleu_threshold=0.1):
    reranker_data = {'question': [], 'candidate': [], 'label': [], 'short_question': []}
    for idx, row in tqdm(df_70k.iterrows(), total=len(df_70k)):
        text = f"{row.prompt}\n{row.A}\n{row.B}\n{row.C}\n{row.D}\n{row.E}"
        truth = row.reference_sentence
        candidates = [id2text[i] for i in indices[idx]]
        bleu_scores = [
            sentence_bleu(
                [truth.split()], candidate.split(),
                smoothing_function=SmoothingFunction().method4,
            )
            for candidate in candidates
        ]
        for score, candidate in zip(bleu_scores, candidates):
            reranker_data['question'].append(text)
            reranker_data['candidate'].append(candidate)
            reranker_data['short_question'].append(row.prompt)
            if score > bleu_threshold:
                reranker_data['label'].append(1)
            else:
                reranker_data['label'].append(0)
    reranker_data = pd.DataFrame.from_dict(reranker_data)
    return reranker_data
```

Line by line: each row of a public 70k question set comes with the Wikipedia sentence it was written from (`reference_sentence`). The query is the prompt plus all five options. `indices[idx]` holds the top 20 passages his own retriever returned for that question from his own corpus, through a separate IVFPQ index (about 8 GB, `nlist=10`, 64 sub-quantisers) built only for this purpose. Each passage is scored by sentence-BLEU against the reference sentence, smoothed so short overlaps do not score zero; above **0.1** is a positive, below it a negative. Every negative is a *hard* negative, because it is a top-20 retrieval hit. Training then downsampled negatives to three per positive and ran two epochs at lr 1e-5, batch 16.

![Podpall's reranker labels on one illustrative question: of the top 20 retrieved passages, the 4 with sentence-BLEU above 0.1 become positives and the other 16 hard negatives, downsampled to three per positive so 12 are kept and 4 dropped](/imgs/blogs/kaggle-llm-science-exam-solutions-34.webp)

His two ingredients, in his words: candidates must come "from the same distribution" as at inference (his passages, not the dataset's bundled context), and hard negatives only work if you start from a model that already reranks, because a raw model "will fail miserably on hard negatives". At inference the tuned reranker scores the 500 candidates and the top 10 become the context.

**Readers and 70B models.** Five `deberta-v3-large` folds, first pretrained on about 700k low-quality questions generated from the 270k STEM articles plus RACE, then trained two epochs on Deotte's 60k; three ELECTRA-large folds ("2 folds failed") and five RoBERTa-large folds on 60k plus the 70k set; blended 0.5 / 0.3 / 0.2. Closed-book, DeBERTa beat the others by 0.1 (0.75 against 0.65); with context the gap shrank to about 0.005 for ELECTRA and 0.015 for RoBERTa, which is why they earned a place. The 500 least confident questions went to Platypus2-70B-instruct and Xwin-LM-70B, run layer by layer from simjeg's and CPMP's uploads with a yes/no prompt, and fused 0.6 Platypus, 0.3 Xwin, 0.1 encoders. The runtime trick is in a reply: the bottleneck is loading weights from slow Kaggle storage, so all 500 questions pass through one layer before the next loads; that is also why it stops at 500, since activations for all 4,000 would not fit.

His progression (private / public): five DeBERTas with the untuned reranker **0.894 / 0.893**; plus Platypus on 500 hard questions **0.91 / 0.909**; new encoders **0.912 / 0.914**; tuned reranker **0.927 / 0.922**; plus Xwin **0.928 / 0.926**.

![Podpall's ablation of the final 0.9284 submission: removing the tuned reranker costs 0.0171, removing both 70B LLMs 0.0119, Electra plus RoBERTa 0.0038, and each single retriever or LLM a thousandth or two](/imgs/blogs/kaggle-llm-science-exam-solutions-10.webp)

The leave-one-out table (private) is the most informative ablation in the competition: final **0.9284**; without the reranker **0.9113** (−0.0171); without both LLMs **0.9165** (−0.0119); without ELECTRA and RoBERTa **0.9246** (−0.0038); without MiniLM **0.9258** (−0.0026); without bge-small or without Xwin **0.9272** (−0.0012 each); and without Platypus2 **0.9288**, which is *better* by 0.0004 private and 0.0023 public. "Slightly better scores could have been achieved without it!" Either 70B covers most of the other's contribution, as you expect from two readers of the same text, and the reranker is worth more than both together. He added a caution worth keeping: "without 70b LLM in the ensemble, the gain from reranker would not be that big. But it needs to be checked." Better context helps a big reader more than a small one. For how such rerankers are trained, see [reranker models: training and fine-tuning](/blog/machine-learning/large-language-model/reranker-models-training-finetuning-case-studies).

**Assessment.** Podpall's result is the strongest evidence in the competition for "rerank before you read": a 110M-parameter cross-encoder with automatically labelled hard negatives outweighs two 70B models. The BLEU labelling trick is general: whenever your training questions were written from known passages, you can label retrieval hits for free. His weak link, by his own account, was first-stage retrieval with two untuned tiny embedders; H2O, with five larger embedders and no reranker, attacked the same problem from the other end, and the two approaches finished 0.0048 apart.

## Ranks 4 to 10, one solution at a time

### 4th: Preferred Scantron, the DeBERTa-only exception

Preferred Scantron (mitmul, Yiemon773, hayaocelot and deoxy, all at Preferred Networks) is the only top-seven team with no LLM reader, and it reached 4th on both boards with **99 submissions**, the fewest of any top-seven team (1st used 435). Besides the [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446307) they published the retrieval code as [`4th-elasticsearch-retrieval-example`](https://www.kaggle.com/code/linshokaku/4th-elasticsearch-retrieval-example) and the Elasticsearch install as a dataset, and Yiemon773's notebook list holds the ensemble notebook [`publish-0-91783`](https://www.kaggle.com/code/yoichi7yamakawa/publish-0-91783-ddp-e150-e120-e113-e107). PFN lists the result on its [milestones page](https://www.preferred.jp/en/company/milestones/) but published no blog post.

**Elasticsearch inside the kernel.** The cirrussearch dump was split into sentences, and each sentence became one Elasticsearch document with consecutive ids in article order, so a hit's neighbours are id ± 1. The index on disk is at least 34 GB. Kaggle's input directory is read-only and Elasticsearch writes at startup, so the notebook copies the install to a temp folder *except* the index, symlinks the read-only segment files back, deletes lock files and starts the server as a daemon. Each sentence of the prompt and of every option becomes a keyword query (verbatim from the retrieval notebook, Apache-2.0):

```python
def get_retrieval_sentence(item):
    clean_keywords = list(set([x for x in item["keywords"] if x not in stopwords_set]))
    query = {
        "bool": {
            "should": [
                {"match": {"sentence": keyword}} for keyword in clean_keywords
            ]
        }
    }
    res = es_search(index="sentence", query=query, size=SEARCH_TOP_K)
    results = []
    for k in range(len(res["hits"]["hits"])):
        results.append(
            {
                "id": item["id"],
                "type": item["type"],
                "k": k,
                "score": res["hits"]["hits"][k]["_score"],
                "sentence_id": res["hits"]["hits"][k]["_id"],
            }
        )
    return results
```

Line by line: the keywords of one sentence (NLTK tokens, stopwords and punctuation removed, deduplicated) each become a `match` clause in a `bool.should`, so a sentence scores by BM25 over however many keywords it shares, with no keyword required. Ten hits come back per query, recorded with their score and id. Around the function the notebook adds two rules: if an option's first sentence has no full stop or question mark it is treated as a continuation of the question and the prompt's last sentence keywords are prepended, and every hit is widened by one sentence on each side within the same article before adjacent hits are merged into passages.

![Preferred Scantron's pipeline on one question: each sentence of the prompt and options becomes an Elasticsearch query, the sentence hits are ranked three ways, and the reader packs prompt and choices first, then as much context as fits in 512, 768 or 1,280 tokens](/imgs/blogs/kaggle-llm-science-exam-solutions-11.webp)

**Three context rankings.** The same hits were ranked three ways: v3 by Elasticsearch score, v5 by fuzzy partial-match ratio against the question (`rapidfuzz.fuzz.partial_ratio`), and v7 by semantic similarity (`msmarco-bert-base-dot-v5` for prompt sentences, `all-mpnet-base-v2` for options). Retrieval was tuned zero-shot, first with Llama-2-7B judging on `train.csv`, later with their own context-trained reader on a 2,000-row holdout, so "no model training was inserted" into the retrieval loop and iteration was fast.

**The reader.** DeBERTa-v3-large trained on Deotte's 60k and a 40k set, prompt and choices placed first and context packed after; lengthening the input from 512 to 768 to 1,280 tokens "kept improving" (no per-length scores published). The experiment names encode lr 1e-5 with layer-wise decay. Validation was 2,000 rows of the 60k set; `train.csv` was "too easy for validation and was hardly useful", and they trusted the correlation between those 2,000 rows and the LB, shown in a scatter in the writeup.

**The ensemble, from the notebook.** Six runs of four DeBERTa checkpoints, weights optimised on the 2,000-row validation set: the e150 model on all three context rankings carries about two thirds of the weight (0.238 on v3, 0.202 on v5, 0.233 on v7), and three other checkpoints on v7 share the rest. Ensemble CV: **0.9178**. Their own note explains it: "Even during training, v7 only was good, but ensembling with multiple contexts during inference improved performance. This likely indicates that the diversity of the retrievers ensures the search results."

**Assessment.** Sentence-level keyword search is a near-exact match for questions GPT-3.5 wrote by paraphrasing one Wikipedia sentence; Scantron bet everything on that property and finished 0.0056 behind the winner with no model larger than 435M parameters and a quarter of the winner's submissions. The evidence for "retrieval diversity beats reader diversity" is the weight table: one checkpoint on three rankings outweighs three checkpoints on one. The fragility is the same as the strength: a sentence-keyword engine would do far worse on questions not written from a single sentence. For a production system, an in-process BM25 engine with sentence-grain documents and neighbour expansion is a cheap baseline worth having before any dense index.

### 5th: Preferred ChattyKids, a 70B on a 16 GB GPU

ChattyKids (flowlight, zaburo, corochann, qhapaq49, charmq, also PFN) wrote "Llama 2 70B meets Sparse & Dense Retrievals" ([writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446293)) and published the full [three-stage inference notebook](https://www.kaggle.com/code/zaburo/llm-sience-exam-5th-place-solution), its [source code as a dataset](https://www.kaggle.com/datasets/zaburo/llm-science-exam-5th-solution-source-code) and a five-minute [Kaggle Solution Walkthrough video](https://www.youtube.com/watch?v=wB6Be_H-Xkk). The source dataset carries no licence, so the code below is paraphrased.

**Own Wikipedia parse.** Their dataset-comparison table is the clearest statement of the parsing problem: the jjinho Kaggle dump drops some pages and every template; the Hugging Face `wikipedia` set uses `mwparserfromhell`, which drops all templates and the `<math>` tags. They patched `wikitextparser` to keep the text of `{{val}}` and `{{math}}` templates (so `{{math|''W''(''x'', ''p'')}}` becomes `W(x, p)`), keep `<math>`, and drop tables and references. In hindsight corochann wrote: "I feel it is better to use CirrusSearch dump data (I didn't know that during the competition)."

**Three retrievers.** **BM25** via pyserini over **74 million** paragraphs, Lucene k1 0.9 and b 0.4, one query per question (prompt plus all five options), top 2 hits of at most 2,000 characters; the ORQA paper's argument motivated it: "On datasets where the questioner already knows the answer, a traditional IR system such as BM25 is sufficient." Indexing took "several hours"; 200 searches take about two minutes. **instructor-xl** over sentence blocks of all of Wikipedia, its 300 GB index quantised to a 9 GB FAISS file (plus a 32 GB text database). **bge-large-en-v1.5** over the 270k STEM paragraphs with titles prepended, two FAISS shards of 15 GB. The video's explanation of the mix: dense retrieval over all of Wikipedia was what medal teams used, "however we cannot use it because of computational time", so sparse search covered the whole encyclopedia and dense search the likely subset.

**Readers.** Base `Mistral-7B-v0.1` and `Llama-2-70b-hf` (no instruction tuning, chosen on MMLU), fine-tuned with QLoRA on an A100 80GB with hyperparameters "almost exactly the ones in QLoRA's paper" except a smaller batch; the concrete r, alpha and lr are not published. They read the next-token probability of " A" to " E". Mistral ships as 16-bit merged weights; the 70B as 80 per-layer 4-bit files of about 481 MB each, under 40 GB in total. "4bit quantization achieved nearly the same accuracy as 16bit in the inference of the pretrained model."

![Running a 70B model on a small GPU: the 80 decoder layers stay on disk as quantised per-layer files, one layer at a time is loaded and every question's hidden state passes through it before the next layer loads](/imgs/blogs/kaggle-llm-science-exam-solutions-13.webp)

**Layer-by-layer 70B, as implemented.** The source's `out_of_core_grouped_inference.py` works like this, in pseudocode:

```python
# Paraphrase of ChattyKids' out_of_core_grouped_inference.py (source licence unknown).
hidden = [embed(batch) for batch in all_batches]      # every question embedded once
next_layer = background_load(layer=0)                 # 1-worker thread pool
for i in range(num_layers):                           # 80 for Llama-2-70B
    layer = next_layer.result()                       # 4-bit file -> fp16 weights on GPU
    if i + 1 < num_layers:
        next_layer = background_load(layer=i + 1)     # prefetch while this layer computes
    for b, h in enumerate(hidden):                    # every batch through this one layer
        h = layer(h.to(gpu), attn=xformers_memory_efficient_attention)
        hidden[b] = h.to(cpu)                         # park activations on CPU
    del layer
logits = lm_head(norm(last_token_of_each_rotation(hidden)))
```

The design hides disk latency behind compute (the next layer loads while the current one runs), keeps GPU memory at about **6 GB** whatever the context length thanks to xformers' memory-efficient attention, and parks activations on the CPU. They built it "long before" simjeg's public notebook appeared, with "roughly the same process".

**Packed TTA.** A multiple-choice LLM is sensitive to option order, so they averaged five rotations of the options. Five separate passes would re-read the context five times; instead they packed `{context} {Q} {A B C D E} {B C D E A} ... {E A B C D}` into one sequence and "set the attention_mask appropriately to reduce the inference of the long common part to only once". The code finds the longest common token prefix of the five prompts, appends the five suffixes, restarts the position ids at the prefix length for each suffix, and then blocks every suffix's attention to earlier suffixes:

![The packed five-rotation TTA attention mask: a shared context and question prefix with ordinary causal attention, followed by five option rotations that each attend to the whole prefix and causally to themselves, with attention to earlier rotations blocked](/imgs/blogs/kaggle-llm-science-exam-solutions-35.webp)

```python
# Paraphrase of the mask construction in out_of_core_grouped_inference.py.
mask = causal_lower_triangle(L)                      # L = prefix + 5 * suffix_len
for r in range(5):                                   # row block: suffix r
    for c in range(r):                               # column block: an earlier suffix c
        mask[block(r), block(c)] = -inf              # suffix r must not see suffix c
position_ids = prefix_positions + [prefix_len + t for t in suffix_positions] * 5
answer_logits = logits[prefix_len + r * suffix_len + last_index[r]] for r in range(5)
prediction = mean_over_r(unrotate(softmax(answer_logits[r]), shift=r))
```

It is the same idea as H2O's KV-cache reuse, expressed as a mask so it also works inside a layer-streamed 70B where no cache API exists. The effect, per the writeup: TTA "was most effective with pretrained models without any retrieval", decreased "drastically" with retrieval or QLoRA, but "remained effective to the end". A single 70B with BM25 top-2 and 5× TTA scored **0.925** private on its own.

![The confidence cascade: every question goes to a Mistral-7B ensemble, the least-confident 40% to Llama-2-70B, and the least-confident 5% to Llama-2-70B again with two to three times longer context](/imgs/blogs/kaggle-llm-science-exam-solutions-12.webp)

**The cascade, from the notebook.** Stage 1 runs Mistral-7B twice (BM25 top-2 context; bge plus instructor context) and averages. Stage 2 sends rows below the 40th percentile of stage-1 confidence to Llama-2-70B with four chunks. Stage 3 sends rows below the 12.5th percentile of *stage-2* confidence (0.4 × 0.125 = 5% overall) to the 70B again with three bge chunks, two to three times longer. The blend, absent from the writeup, is stage 1 + 2 × stage 2 + 3 × stage 3 on the rows each stage touched. Mistral alone scored 0.919 private; the walkthrough video says the 70B beat Mistral by about 1%, which "elevate[d] us from Silver medal to Gold Medal".

**Validation and what failed.** Three local sets never used for training: `train.csv` (200, which reached 0.995), YALICKJ's 300, and 1,000 of their own GPT-3.5 questions written from "an abstract and 1 paragraph" with a "super difficult" prompt. Their rule, "we did not submit methods which do not work well in our local dataset", ruled out a custom query from the forum and fine-tuning the embedders, and it took them from 14th public to **0.926279, 5th private**.

**Assessment.** ChattyKids is the best-engineered big-model entry: theirs is the only fine-tuned 70B documented in a top-ten writeup, and the out-of-core loop plus packed TTA is reusable for anyone serving a model larger than their GPU on batch workloads. The cascade concentrates expensive compute where confidence is low, and the 1, 2, 3 blend weights let the strong model overrule the cheap one only where it ran. What it bought over a single Mistral was about 0.007; what it cost was a custom inference engine. Compared with Podpall, who ran zero-shot 70Bs on 500 questions and found one of them redundant, a fine-tuned 70B on 40% of the test is the more convincing case that big readers help when the context is good.

### 6th: RAG to riches, fine-tune everything on synthetic questions

Abhishek Thakur, Trushant Kalyanpur, Udbhav Bamba, Raja Biswas and Nicholas Broad published a [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/447647), a GitHub repository with the training code ([rbiswasfc/llm-science-exam](https://github.com/rbiswasfc/llm-science-exam)), the [inference notebook](https://www.kaggle.com/code/ubamba98/a08-exam-solver?scriptVersionId=145861577) and a [retriever data-prep notebook](https://www.kaggle.com/code/conjuring92/retriever-data-prep-v4/notebook). The repository has no licence file, so its code is paraphrased; the notebook excerpts are quoted.

**Corpus and synthetic data.** They crawled STEM categories such as "Concepts in physics" and "Physical quantities" recursively through the Wikipedia API into about 500k pages, split by section and then into roughly 300-token chunks, each stored twice: a short form for embedding and a longer form overlapping its neighbours for the reader. Questions were generated with GPT-3.5, GPT-4, Llama-2-70B and Falcon-180B (counts not published) and used to train both the retrievers and the readers.

**Retriever fine-tuning.** `gte-base` and `bge-base-en-v1.5` were trained as dual encoders (separate query and content towers from the same backbone, mean pooling) with a symmetric InfoNCE loss: cosine similarity divided by a temperature of 0.05, cross-entropy from queries to chunks and from chunks to queries, averaged. The repo config trains six epochs at lr 4e-6 with batch 384. Two batching modes alternate with probability 0.5: "topic batching" fills a batch from 8 to 32 question clusters so that questions about the same topic act as hard negatives, and the other mode adds explicitly mined hard negatives, re-mined from the current model at each evaluation with the mining depth shrinking from 32 to 16 and the ratio rising. Raja Biswas reported the gain in a comment: for a span reader with a MiniLM retriever and top-2 context, fine-tuning lifted the score from **0.829 to 0.841**.

**Dynamic context selection.** A `deberta-v3-base` cross-encoder rescored the hits, and the number of chunks kept per question was decided by a relative threshold (inference notebook, cell 82):

```python
    pred_df['score'] = pred_df[['retriever_score', 'ranker_score']].apply(
        lambda x: 0.3*x[0] + 0.7*x[1], axis=1
    )
    agg_df = pred_df.groupby("query_id")["content_id"].agg(list).reset_index()
    score_agg_df = pred_df.groupby("query_id")["score"].agg(list).reset_index()
    agg_df = pd.merge(agg_df, score_agg_df, on="query_id", how="left")
    agg_df = agg_df.rename(columns={'content_id': 'content_ids', 'score': 'scores'})

    margin = cfg.margin
    min_n = cfg.min_n
    max_n = cfg.max_n

    agg_df['th'] = agg_df['scores'].apply(lambda x: max(x) - margin*max(x))
    agg_df['top_n'] = agg_df[['scores', 'th']].apply(lambda x: len([y for y in x[0] if y>=x[1]]), axis=1)
    agg_df['top_n'] = agg_df['top_n'].apply(lambda x: max(min_n, x))
    agg_df['top_n'] = agg_df['top_n'].apply(lambda x: min(max_n, x))
```

Line by line: each candidate's score is 0.3 retriever plus 0.7 reranker. Scores are grouped per question; the threshold is 88% of the best score (`margin: 0.12` in the config); the count of chunks above it is clamped between `min_n = 1` and `max_n = 6`. A question with one clear hit keeps one chunk instead of being padded with noise; a question with several near-equal hits keeps them all. The readers then see sliding two-chunk windows over ranks [0,1], [1,2] and [2,3], each as a separate input, with predictions averaged; that is where "the top 2 to 4 contexts" in the writeup comes from.

![Dynamic thresholding on one illustrative question: eight chunks scored by 0.3 retriever plus 0.7 reranker, a threshold at 88 percent of the best score keeps four, and the reader sees three sliding two-chunk windows whose predictions are averaged](/imgs/blogs/kaggle-llm-science-exam-solutions-36.webp)

**Readers.** The span model puts all five options into one DeBERTa-v3-large sequence, `[CLS] prompt [SEP] context <|startofspan|> A <|endofspan|> ...`, mean-pools each option's tokens and scores them with one linear layer, so the options see each other through self-attention; it was trained in two stages (512-token context at lr 3e-6, then a "specialization with difficult MCQs" at 1,024 tokens and lr 1e-6). Udbhav Bamba's comment: a single span model with one retriever and the reranker scored "around 0.914 (Submission time: 22 mins)", and the span model added "close to 0.006" to the ensemble. A DeBERTa multiple-choice head and PET added diversity. `Mistral-7B-OpenOrca` with LoRA (r 16, alpha 16, lr about 3e-4, all linear layers and embeddings, bf16 training) predicted the answer letter with all options visible, after flan-t5, Llama-7B/30B/70B were tried. The final blend is a plain mean of seven models: three span, three text-classification, one Mistral.

**Routing to a 70B.** The high-entropy questions went to a zero-shot 70B. The notebook's routing code (cell 195):

```python
ens_df = ens_df.groupby('id')['prediction'].agg(list).reset_index()
ens_df['prediction'] = ens_df['prediction'].apply(lambda x: np.mean(x, axis=0))
ens_df['entropy'] = ens_df['prediction'].apply(lambda x: entropy(x))
entopy_df = ens_df.copy()
entopy_df = entopy_df.sort_values(by='entropy', ascending=False).reset_index(drop=True)

all_ids = entopy_df['id'].unique().tolist()
RUN_FRAC = 0.1

N = len(all_ids)
N_high = int(RUN_FRAC*N)

high_ids = list(entopy_df.head(N_high)['id'].values)
```

Line by line: the seven readers' probabilities are averaged per question, the Shannon entropy of that five-way distribution measures how flat it is, and the top `RUN_FRAC` by entropy are routed. The writeup's summary says the top 5% went to `platypus2-70b-instruct` and `sheep-duck-llama-2`; its body says the last submissions passed "5-10%", and the published notebook routes **10%** to Platypus2 alone, scoring each option by the "yes" token and *replacing* the ensemble's answer for those questions. Which variant produced 0.925914 is not stated. The figure below shows the version the writeup summarises.

![RAG to riches: a cross-encoder scores the top 10 passages and keeps the 2 to 4 above a dynamic threshold; questions whose option probabilities are flat, the top 5% by entropy, go to two zero-shot 70B models](/imgs/blogs/kaggle-llm-science-exam-solutions-14.webp)

![How to ask a 70B: on the team's local validation, scoring all five options at once with letter tokens reached 0.910, against 0.886 for the yes token, 0.888 for the no token and 0.891 for yes minus no when options are scored one at a time](/imgs/blogs/kaggle-llm-science-exam-solutions-37.webp)

Their one ablation table is about this step, on local validation with Sheep-duck-llama-2: all options at once with letter tokens **0.91**; one option at a time with the yes token **0.886**, the no token **0.888**, yes minus no **0.891**. "We couldn't figure out how to do that on Kaggle": layer-streamed inference made the one-option-at-a-time format the practical one. A QLoRA fine-tune of the 70B hit bugs they could not fix in time, and they started the 70B work only five days before the deadline. "We did get lucky because our best scores came on the final day."

**Assessment.** RAG to riches is the clearest case of retriever fine-tuning paying off (+0.012 on a single pipeline) and the dynamic threshold is the most portable idea: a relative cut-off adapts context size to how sure the reranker is, which every production RAG system should do instead of a fixed top-k. The 70B routing helped little and was assembled late; the ablation shows the format they could run was 0.02 worse than the one they could not. Compared with Podpall, who labelled reranker data with BLEU and kept a fixed top 10, they invested in the retriever and adapted the count; the two finished 0.0025 apart.

### 7th: days, an LLM trained as a reward model

days (Takashi Someya, Darek Kleczek, anonamename and YumeNeko) published a [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/447155) with two verbatim tables and, after Chris Deotte asked, their [SFT LoRA weights](https://www.kaggle.com/datasets/takashisomeya/llm-science-exam-lora-weights) and [reward-model LoRA weights](https://www.kaggle.com/datasets/kashiwaba/llm-science-exam-causallm-rewardmodeling) with inference scripts and training logs. YumeNeko also wrote a [Japanese roundup of the top solutions](https://zenn.dev/yume_neko/articles/7347ba6b081e93).

**Four context sources.** A newer 2023-08-01 dump searched by `gte-small` over whole articles (in 256-token pieces) then TF-IDF over sentences, adapted from JJ's open-book notebook; MB's 270k set with TF-IDF; the same set with `gte-small`; and Cohere's English Wikipedia paragraphs with a TF-IDF vectoriser fitted on the first 10M paragraphs, stored in four batches of 10M rows and searched with `sparse_dot_topn`, on the hypothesis that "paragraph-based search and sparse method may be better than dense methods specifically for the competition data".

**The reward-model reader.** They modified trl's `RewardTrainer` to train an `AutoModelForCausalLM` on `<context> #### <prompt> #### <option> #### `, comparing the logit of the next "yes" token for the correct option ("chosen") against each wrong option ("rejected"). The trainer itself was not published; the released inference script reads the trained model like this (paraphrased, licence unknown): for each of the five options, build that string with the context cut to 1,500 characters, run one forward pass, take the last position's logit for "yes", then softmax across the five. The training artefacts give the configuration the writeup omits: LoRA r 8, alpha 4, dropout 0.1 on all projections; lr 2e-4 cosine with 10% warmup, Adafactor, effective batch 16, one epoch configured. The shipped Mistral-7B checkpoint is from step 1,509 of 15,086, a tenth of an epoch, at 0.97 pairwise accuracy on about 800 evaluation questions.

![days' reward-model reader: the causal LM reads context, prompt and one option and emits a "yes" logit; training pushes the correct option's logit above a wrong one's, and it beat plain fine-tuning, 0.897 against 0.874 private for Mistral-7B](/imgs/blogs/kaggle-llm-science-exam-solutions-15.webp)

Their single-model table (Wikipedia-20230801 context only, private / public): Mistral-7B-v0.1 SFT **0.874 / 0.868**, as a reward model **0.897 / 0.888**; Mistral-7B-OpenOrca SFT **0.882 / 0.876**, reward model **0.896 / 0.888**; OpenOrca-Platypus2-13B SFT 0.872 / 0.880; Llama2-chat-AYT-13B SFT 0.872 / 0.875. The reward formulation is worth **+0.023** private on Mistral-7B and **+0.014** on OpenOrca, and a 7B reward model beats every 13B SFT model. The SFT models were QLoRA with r 16, alpha 32 and a prompt that asks for a single letter; "shuffling the choices during the training worked a bit".

**The cascade and the blend.** Inference ran DeBERTa first in stages; questions whose top probability exceeded 0.7 were dropped as easy, freeing time for three LLM runs inside nine hours. The final blend, verbatim from the writeup, is eight DeBERTa-v3-large runs (512 and 1,024 tokens, three checkpoints across the four contexts) with weights 1.0 or 0.5, plus Mistral-7B reward model on the 2023-08 dump (1.25) and on the 270k TF-IDF context (1.5) and OpenOrca-Platypus2-13B SFT (1.25). Weights were chosen on about 3,000 questions they generated with ChatGPT from the 130k STEM articles, because `train.csv` saturated at 0.99.

**Assessment.** A pairwise loss over options is what MAP@3 rewards: it optimises the ordering of correct over incorrect, not the calibration of each option alone, the same idea as [reward modelling from human preferences](/blog/machine-learning/reinforcement-learning/reward-modeling-from-human-preferences). The +0.023 is one of the largest single-technique deltas anyone reported on a fixed backbone, and the idea transfers to any LLM ranking task. One caveat: the released configs show the two runs also differed in LoRA settings (r 8, alpha 4 against r 16, alpha 32), so the loss may not own all of the gain. It is also cheaper than it looks: the shipped checkpoint had seen a tenth of an epoch. Against H2O's binary BCE head with a cross-option feature, the reward model reaches order-free comparison through the loss rather than the architecture; the two are complementary. **What it bought:** 0.925184 private, 5th public to 7th private.

### 8th TT and 9th SUSTech BDI: no writeup

Neither team published a solution, and a search of GitHub, Kaggle, Zhihu, CSDN and arXiv found nothing from TT (8th, 0.924507, 13th public). SUSTech BDI (9th, 0.923205) includes simjeg, author of the public [Platypus2-70B notebook](https://www.kaggle.com/code/simjeg/platypus2-70b-with-wikipedia-rag) that most 70B entries built on. Its last version notes that "the model below has been finetuned by the SUStech team" and loads a Platypus2-70B with a scalar value head in place of the LM head, run layer by layer with the context prefix cached and the five options as suffixes. A teammate wrote that their DeBERTa "was still not well-trained enough... it's only 0.91-0.92 on legacy retrieval". What the final submission blended, and with what weights, is unknown; we do not describe a method neither team published.

### 10th: kami, one DeBERTa and ten contexts

kami (solo) published a [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446248) titled "10th(11th)" and the final notebook, [`11th-solution`](https://www.kaggle.com/code/kami634/11th-solution); the title is one place high because the team originally in 10th was [removed after the deadline](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446797) for using new accounts to get round the team-merge submission cap.

**Four corpora, ten contexts.** Two Wikipedia dumps (the database backup through `wikiextractor`, complete but with some formulas rendered as placeholders like "formula_1"; and cirrussearch) plus MB's 270k set in Cohere and parsed form. On the dumps, articles were split into 200 to 250-character pieces, indexed with IVFPQ to fit in memory, and searched for the top 10 articles; those articles were then cut into sliding windows of sentences and searched exactly with a flat index, "because a single sentence is too short" and fixed sentence groups can cut the answer in half. The notebook uses three window/stride pairs, 3/2, 4/3 and 5/4 sentences, with `gte-small`, `bge-small-en` and `multilingual-e5-small`; the 270k set adds four embedder contexts and one TF-IDF context. That makes **ten** contexts in the final blend.

**One model, max ensemble.** One DeBERTa-large multiple-choice model trained on a 60k GPT-3.5 set reads all ten, truncated to 150 words in training and 300 at inference. The ten softmaxed outputs are combined by element-wise **maximum**: if any context holds the answer the model is confident there, otherwise flat, so the max is "robust, less likely to overfit, but better performance than simple blending". Asked by CPMP, he added nuance: with four contexts the mean was better, and max won locally only with ten.

![The max-probability ensemble, illustrated: four contexts each give five option probabilities; the context that holds the answer is peaked on one option while the others stay flat, so the per-option maximum keeps the signal that a mean would blur](/imgs/blogs/kaggle-llm-science-exam-solutions-16.webp)

**The post-process.** The writeup describes "modification of predictions by tf-idf with (4,7)-gram for specific conditions... to correct what is obviously wrong". The notebook's actual rule (n-gram range 3 to 7) is narrow:

```python
    df["should_swap"] = (
        (df["prob_diff"] < 0.3)
        & (df["dist_1_2_rate"] < 0.5)
        & (20 < df["first_len"])
        & ((0.01 < df["first_tfidf"]) | (0.01 < df["second_tfidf"]))
        & (df["second_tfidf"] / (df["first_tfidf"] + 1e-9) > 1.1)
    )
```

Line by line: swap the top two options only when the model is unsure (probability gap under 0.3), the two options are near-duplicates (normalised edit distance under 0.5), the top option is longer than 20 characters, at least one has some TF-IDF overlap with the retrieved context, and the second option's overlap is more than 1.1 times the first's. It is the same problem lytic's masked LM attacks (options differing by a few words), solved with a character n-gram lookup in the context instead of a model. A query rewrite that turns the question and options into a declarative sentence moved public +0.003 and private −0.001, so he kept both versions.

**Assessment.** 0.922215, 16th public to 10th private, solo, with one DeBERTa. The max ensemble is the right aggregator for "many contexts, at most one of which holds the answer", and ranks 12 and 17 used it too, while 13th combined max with mean and 20th found max plus mean would have added about a thousandth. It is fragile in the way kami himself noted: with few contexts a single overconfident wrong one wins. The near-duplicate swap is a nice example of a targeted rule for a known error mode, worth a few questions, not a strategy.

## Ranks 11 to 20

**11th, ScienceGPT** ([writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446660), tied on 0.921329 with 12th). They noticed MB's 270k STEM set "did not cover all the 154 articles" behind the questions they could trace, re-ran the clustering notebook with adjusted parameters until a 480k-article set did, and read four contexts (their own FAISS index with three recall paths, a sentence-based open-book context, the 270k set and the 480k set) with eight DeBERTa-v3-large checkpoints, a "one-shot" DeBERTa reading all five options in one pass, and a Llama-2-7B LoRA that took three hours at 512 tokens. "llama2 model gave us 0.003 boost for ensemble"; the one-shot DeBERTa has no stated gain. Training on better context did not improve the model. **Assessment:** corpus coverage measured against traced source articles is a good habit; the 7B reader's 0.003 for three hours of runtime is the expensive end of the trade.

**12th, kaggle is few shot learner** ([writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446301); code in [nat-nischw/kaggel-llm-science-exam-2023](https://github.com/nat-nischw/kaggel-llm-science-exam-2023), Apache-2.0, and a [120k-row RAG dataset](https://huggingface.co/datasets/natnitaract/kaggel-llm-science-exam-2023-RAG)). They searched 56 million `bge-small-en` vectors (35M Cohere plus 21M from 1,000-character chunks of the 2023 dump) as about six flat indexes of 10 GB per Wikipedia, "100GB+ of only retrieval part", loading one at a time; compression (`OPQ64,IVF65536_HNSW32,PQ64` via autofaiss) "resulted in low accuracy". The roughly 90 retrieved articles were reranked by TF-IDF, which beat `bge-reranker-large` ("a lot better. I dont remember the exact number"). Their retrieval script slides a 100,000-row window of the corpus through a sparse matmul and keeps the top 10 per chunk, the sparse twin of H2O's loop. They fell from 2nd public to 12th. **Assessment:** an untuned neural reranker losing to TF-IDF is consistent with Podpall's finding that rerankers need in-distribution hard negatives; the slide from 2nd shows how far 800 public questions can mislead.

**13th, kurupical** ([writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446231); experiments and about 120 dated notebooks in [kurupical/llm_science](https://github.com/kurupical/llm_science), no licence, so paraphrased). The richest research log in the top 20. He switched to cirrussearch for the numbers, built a **250-question retrieval benchmark** from ChatGPT questions on articles starting with "a" (0.94 recall@1 and 1.0 recall@30 there, about 0.85 recall@1 on questions from all of Wikipedia), and chose chunking (at least 90 words, last three sentences overlapping) from seven variants by LB because "retrieval accuracy was not correlated with LB". Readers: four DeBERTa-v3-large variants (including `OpenAssistant/reward-model-deberta-v3-large-v2`, best at 0.875, and `deberta-v3-large-squad2`, worst at 0.866) at lr 1e-6. His notebooks show the length trade-off: trained at 256 tokens, one model scored 0.872 / 0.878 / 0.880 / 0.875 inferring at 256 / 384 / 512 / 768 with 2 / 3 / 4 / 7 chunks, and models trained at longer lengths scored slightly higher in CV (0.8727 at 512 against 0.8670 at 256), but 256 won on the LB.

![kurupical's retrieval-rank TTA on his 300-question validation set: four context windows of the same model score 0.841, 0.839, 0.838 and 0.816 alone, while max plus mean over the first two, three and four windows scores 0.861, 0.878 and 0.867](/imgs/blogs/kaggle-llm-science-exam-solutions-27.webp)

His TTA ran the same model on four context windows (ranks 0 plus 1 to 5, 0 plus 6 to 10, 0 plus 11 to 15, 0 plus 16 to 20) and combined them by max plus mean. The windows alone score 0.841, 0.839, 0.838 and 0.816 on the 300-question set; combined over the first three, **0.878**. The reported gain was CV +0.010, public +0.007, private +0.005. **Assessment:** deeper windows are individually weaker but carry evidence the top window missed, and the max term picks it up; this is kami's insight reached from the other direction, and the cleanest measurement of it.

**14th, Maxim Tsygankov** ([writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446484); his [750k question set](https://www.kaggle.com/datasets/chubasik/kaggle-llm-science-exam-gpt-ac-dataset/)). He traced every `train.csv` question to its page by hand and saw they came from science *categories*, not hand-picked pages ("Droste effect" sits in Category:Symmetry). He built a corpus of every page in those categories, cut it into 1,500-character segments, had GPT-3.5 write five questions per segment (about 750,000 triplets, his only training set), and fine-tuned e5 and bge on it with same-page passages as hard negatives. His comment gives the retrieval ablation: passage accuracy for e5-large 71% pretrained, **85%** fine-tuned, **91%** with TF-IDF added; bge from about 60% to 89% with both steps. Three DeBERTas read four context variants, including a category-graph search that covered 193 of the 200 training pages. He rose from 47th public to 14th. **Assessment:** the most thorough reverse-engineering of the data generator, and the largest measured retriever fine-tuning gain (+14 points of passage accuracy), which contradicts 5th place's "no gain" and suggests the difference is in-distribution training pairs.

**15th, Life is full of surprise** ([writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446816)). SimCSE-trained sentence models on about 80k pairs gave **+0.015** LB, and a second round with hard negatives mined by the first model another **+0.005**. Five recall paths, the largest searching 6.8M articles (top 1,000 articles, then BM25 or LightGBM to 30, then 20 sentences; 0.885 LB alone), read by two DeBERTas and averaged. They fell from 3rd public to 15th; a comment suspects the full-Wikipedia path got only a fifth of the weight. **Assessment:** solid retriever gains undone by an equal-weight average over unequal paths, the failure kami's max ensemble avoids.

**17th, Sadge** ([writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446242)). Rebuilt Wikipedia's category graph from the SQL dumps, ran a four-level BFS from the STEM root categories to about 1.1 million articles, and rendered them through a **local MediaWiki server** so LaTeX and Lua templates came out exact (Kiwix was tried; MediaWiki was best). Four contexts (bge-small FAISS over the full dump kept as 150 GB of uncompressed embeddings because compression hurt, TF-IDF over the rendered STEM set and Cohere, and a TF-IDF rerank of the FAISS hits), one DeBERTa-v3-large, max ensemble. **Assessment:** the most faithful corpus in the top 20 bought 17th with one reader: corpus quality is necessary, not sufficient.

**18th, Chan Kha Vu** ([writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446261); the full [submission notebook](https://www.kaggle.com/code/chankhavu/fork-of-0-92-submission)). He indexed 54.4 million 128-token passages (stride 96) in an IVF256 + PQ96 index under 6 GB, validated by recall on GPT-3.5 questions with known source passages: about 20 seconds for 4,000 questions at K=100, nprobe 96, recall 0.89 at top 100. With only that index and a public DeBERTa he reached **0.891 public**; a STEM-270k sub-index took it to 0.895; 300k extra science articles were added 12 hours before the deadline. Sentence windows were reranked with `bge-large-en-v1.5` plus BM25. His most quoted line: "Training on worse context gives better models!", about +0.005 LB from training on `bge-small` context. A LambdaRank GBDT reranker lost to the raw embedding score. **Assessment:** the strongest counter-example to "compression hurts"; the difference from 12th and 17th is that he validated the index by recall before trusting it.

**19th, steubk** ([writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446395); [inference notebook](https://www.kaggle.com/code/steubk/llm-mc-qa-openbook-v3-inf-val-tfidf-db450)). A zero-shot `orca-mini-v3-70b` with a yes/no verification prompt, a DeBERTa trained on 24k filtered prompts, softmaxes summed, 7 h 20 min of runtime. His ablation is the cleanest ladder of the context effect:

![steubk's ablation ladder: DeBERTa with no context 0.805 private, with first-step retrieval 0.884, the zero-shot 70B with the same retrieval 0.889, both merged 0.901, the 70B with a TF-IDF second-step rerank 0.906, and both merged with two-step retrieval 0.917; context adds 0.079 and no later step more than 0.017](/imgs/blogs/kaggle-llm-science-exam-solutions-38.webp)

Private (public): DeBERTa without context 0.805 (0.822); with first-step FAISS retrieval 0.884 (0.889); the 70B with the same context 0.889 (0.897); merged 0.901 (0.906); the 70B with a second-step TF-IDF rerank of 3-sentence windows 0.906 (0.904); merged with two-step retrieval **0.917** (0.921). The two models' predictions correlate at 0.943, and Xwin in place of orca-mini scored 0.915 private. **Assessment:** context is worth +0.079, the second retrieval step +0.016, and a zero-shot 70B only 0.005 over a fine-tuned DeBERTa on the same context: the reader matters least of the three.

**20th, SkyFish Up Up** ([writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/448114); [notebook](https://www.kaggle.com/code/wuwenmin/llm-science-ensemble-exp-max)). Four contexts, one DeBERTa-v3-large trained at 1,280 tokens with 18 layers and embeddings frozen, lr 1e-5, two epochs, on 8 RTX 4090s in about four hours; "the `max_length` is much more important than unfreezing layers". He noted a max plus mean ensemble would have reached 0.917. wuwenmin also published the 300-question validation set several top teams used.

**No writeup.** **16th CSP** published nothing, though it is the largest climber in the top 20, from 100th public.

## What each component was worth, side by side

No two teams measured on the same baseline, so these deltas do not add up. Put next to each other, though, they give the best available price list for a retrieval-heavy question-answering system. All figures are private MAP@3 unless marked.

| Component | Team | Measurement | Gain |
|---|---|---|---|
| Retrieved context at all | 1st | six-reader ensemble, 0.815 to 0.933 | +0.118 |
| Retrieved context at all | 19th | one DeBERTa, 0.805 to 0.884 | +0.079 |
| Pairwise reward loss instead of SFT | 7th | Mistral-7B, 0.874 to 0.897 | +0.023 |
| Tuned reranker | 3rd | leave-one-out, 0.9113 to 0.9284 | +0.0171 |
| Second retrieval step (TF-IDF rerank) | 19th | DeBERTa + 70B, 0.901 to 0.917 | +0.016 |
| 7B reader on the hard 57% | 2nd | added to a DeBERTa stack | +0.0159 |
| Retriever trained with SimCSE, then hard negatives | 15th | leaderboard, split not stated | +0.015, +0.005 |
| Logistic head on a frozen 70B | 54th | 0.894 to 0.908 | +0.014 |
| Retriever fine-tuning | 6th | one span reader, 0.829 to 0.841, split not stated | +0.012 |
| Two zero-shot 70B models on 500 questions | 3rd | leave-one-out, 0.9165 to 0.9284 | +0.0119 |
| Eight chunks plus a context reranker | 2nd | 0.9098 to 0.9161 | +0.0064 |
| Retrieval-rank TTA | 13th | reported | +0.005 |
| Five more readers and more retrieval setups | 1st | 0.932 to 0.933 | +0.001 |
| XGBoost stacker, then masked LM | 2nd | two separate steps | -0.0002, -0.0004 |

Three things stand out.

**Evidence beats everything.** Having any context is worth five to seven times the next retrieval improvement. After that, the second-largest group is about *which* evidence reaches the reader: tuned rerankers, a second retrieval step and tuned embedders each bring 0.012 to 0.020, and they do it with components that are tiny next to a 7B reader.

**How you ask the reader matters as much as its size.** Changing the training loss (7th, with some LoRA settings) or only the output head (54th) moved a fixed backbone by 0.014 to 0.023, more than swapping in a 13B did for 7th place. Teams reached for bigger models first because that was the visible lever, and the cheaper one was the scoring rule.

**The bottom rows are inside the noise.** Here is our own rough estimate. For a model at 0.93, the score of one question has a standard deviation near 0.2, so a mean over 3,200 questions has a standard error of about ${0.2 / \sqrt{3200} = 0.0035}$. Two submissions share the same questions, so their difference is less noisy than that, but steps of a few ten-thousandths are still one or two questions changing hands. Read a gain under 0.002 in any of these tables as "no evidence either way".

## The long tail: ranks 21 to 317

Across all ranks I found **48 published solution writeups** (44 linked from the leaderboard, 4 more as forum posts), plus the disqualified former 10th team's explanation: **48 writeups found, all covered**, 17 in the top 20 above, CPMP below, and the other 30 here, each linked in References. Every one used retrieval over Wikipedia. Ranks in bold come from the leaderboard API; several titles differ by a place or two.

**More retrieval paths.** **21st Contextual kagglers** searched about 117M sentences plus TF-IDF and kept strategies in separate blends because mixing hurt. **28th TDK8823** ran seven TF-IDF and FAISS contexts over a CirrusSearch rebuild and says it overfit the public board. **57th YALICKJ** unioned dense and TF-IDF hits over a 435k-title set and documented the GPT-3.5 prompt behind the community's 300-question validation set. **85th PK/AS** blended a 6M-article RAG (0.2) with 270k-set contexts (0.8). **86th Husky Language Processing** repeated the prompt three times in the query. **95th Chris Deotte** argued many diverse RAG pipelines beat more DeBERTas and ran seven in six hours on GPU TF-IDF and FAISS. **193rd Bartley** re-pulled text via the MediaWiki API into about 22M sections. **173rd Jude Hunt** found "Concepts in physics" covered 72% of train in 900 pages.

**TF-IDF over the 270k STEM set, tuned.** **40th mipypf** made sublinear TF its best change and inserted two `<pause>` tokens into context, after the [pause-token paper](https://arxiv.org/abs/2310.02226), which lowered single-model scores. **55th Manuel Paz Pintor** extended the 270k set with 159k similar articles (+0.006) and sublinear TF (+0.005). **67th data_smurfs** found dense retrieval "impossible" to beat TF-IDF here and scored each option separately to afford longer context. **45th RAG finetuning** fixed an ascending sort that put the best context last. **157th Try to get a bronze medal** trained nothing and put the most similar context first. **249th Muj!rush!** (titled 264th) ensembled two public notebooks by maximum probability.

**Training tricks.** **47th Onewo** masked 0 to 8% of context words during training. **68th Assorted South American Mammal** (titled 70th) used FGM adversarial training, +0.01 to 0.02 CV. **30th sugupoko & u-bex** (titled 31st) chose "fewer models, more variations in the data". **50th 4 anchors and 1 captain** found `gte-small` beat MiniLM by about 0.02. **49th bobfromjapan** added a 4-bit Mistral-7B LoRA classifier; extra data raised CV but not private. **69th J&J** hand-set weights after optimised ones timed out.

**Confidence-tiered ensembles and big readers.** **36th PhysicsPhriends** sent unsure questions to Platypus2-70B within the remaining time, about +0.02. **64th One RAG to rule them all** found Elasticsearch "beat all other approaches ... by a big margin". **76th Team ZEXEA AI** filtered 6.2M articles to 4.7M with a topic classifier. **197th Nikhil John** switched contexts at 0.41. **149th Batman** overrode only when all other models agreed. **317th Min-Hsien Weng** ran Platypus2-70B layer by layer.

**Heavy corpus work.** **82nd Ruslan Guseynov** rendered about 6.5M articles on a private MediaWiki and measured recall: `bge-large` 0.727 against MiniLM 0.670.

**Short posts.** **112th SeshuRajuP** found DeBERTa-v3 beat 7B and 13B LoRA models in a four-RAG hybrid. **275th When In Doubt Choose C** (titled 294) shared [code](https://www.kaggle.com/code/kaggleqrdl/pipeline-full) only: BM25 plus FAISS fused by reciprocal rank, "much better than either alone". A post titled **53rd place** (team not found on the private board, rank unverified) ensembled six DeBERTa-base models over TF-IDF context. The **disqualified former 10th** team trained on about 303k rows and found `gte-small` beat MiniLM and bge-small, before an illegal merge removed them.

### The contrasting entry: CPMP's zero-training 70B at 54th

CPMP published "0.894 without training any model" ([writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446232)) with three notebooks, [`llm-008-orig`](https://www.kaggle.com/code/cpmpml/llm-008-orig), [`llm-008`](https://www.kaggle.com/code/cpmpml/llm-008) and [`llm-021`](https://www.kaggle.com/code/cpmpml/llm-021) (the versions online today no longer match the writeup's mapping, and the logistic head now sits in the first). He split Wikipedia into paragraphs of at least 150 characters, about **35 million**, embedded them into roughly 140 GB of 1,024-dimension vectors in 4 GB files of a million rows, and searched by brute force with `faiss.knn_gpu` and no index in about 25 minutes. The query was the average of the prompt embedding and the mean option embedding, so the search ignored option order; the top 8 paragraphs became the context.

The reader was Xwin-LM-70B, switched from Platypus2 because Platypus2 "has a non commercial license hence is not compliant with the competition rules IMHO", run layer by layer on simjeg's code with the prefix cached. In his last-day version the LM head is replaced by a logistic-regression vector on the final hidden state (`llm-008-orig`, Kaggle notebook):

```python
                for j, (prefix, suffix) in enumerate(batch):
                    if layer_name == 'model.embed_tokens':
                        batch[j] = (layer(prefix), layer(suffix))
                    elif layer_name == 'model.norm':
                        # Only keep the last hidden state at this point
                        batch[j] = (None, layer(suffix[torch.arange(n_suffixes), suffix_eos[j]][:, None]))
                    elif layer_name == 'lm_head':
                        logits = suffix[:, 0, :]
                        batch[j] = (logits * lr_coefs).sum(1)
```

Line by line: the model is executed one named layer at a time over every batch. At the embedding layer both the shared prefix (context plus question) and the five option suffixes are embedded; at the final norm only the hidden state at each suffix's last token is kept; and where the LM head would map that 8,192-wide state to 32,000 vocabulary logits, he takes a dot product with `lr_coefs`, a logistic-regression weight vector fitted offline on the last day. It is a linear probe on a frozen 70B.

![CPMP's zero-training ladder against the winner's 0.933: the Xwin-LM-70B yes logit scores 0.892 private, yes minus no 0.894, Platypus2-70B instead 0.896, a logistic-regression head on the last hidden state 0.908, and three DeBERTa readers on three embedders 0.902](/imgs/blogs/kaggle-llm-science-exam-solutions-39.webp)

His ladder, private: the "yes" logit **0.892**; yes minus no **0.894**; Platypus2 instead of Xwin 0.896; the logistic-regression head **0.908** (only 0.894 public, which is why the board looked flat), using 8 h 58 min of the 9 h limit; and an alternative with three DeBERTa readers on three embedders, 0.902. That is 0.025 below the winner with no fine-tuning at all: retrieval plus a big frozen reader gets most of the way, and the top teams fought over the last 3%. The probe's +0.014 over the yes-minus-no score is also among the cheapest gains in this post: CPMP said "training the head yield close to 0.02 improvement" on his local data.

## What the forum taught everyone, and the shake-up

Four public threads set the baseline everyone built on: [Radek Osmulski's GPT-3.5 question sets](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/426174), [Chris Deotte's 60k training set](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/436383), [simjeg's layer-by-layer Platypus2-70B](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/440620) (yes/no per option beat "which is best?", 0.81 against 0.75 LB), and [Mohammadreza Banaei's 270k STEM corpus](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/442595). They shaped the results as much as any private idea: MB's corpus is in the pipelines of 5th, 7th, 10th, 11th, 12th, 15th and 18th, and simjeg's layer loop runs inside 3rd, 19th and 54th.

![Public-to-private rank slope chart for the top 20: H2O stays first, lytic and Podpall rise sharply, while the public second and third place teams fall to 12th and 15th](/imgs/blogs/kaggle-llm-science-exam-solutions-8.webp)

With about 800 public questions a 0.003 MAP gap is two or three questions. The risers chose submissions on local validation; the fallers describe overfitting the public 20%.

## What did not work, and why

**Training on the clean source paragraph (1st, 11th, 18th).** Every synthetic question comes with the passage it was written from, so the obvious move is to train the reader on that passage. H2O found it "a bit worse", ScienceGPT saw no gain from better context, and Chan Kha Vu measured about +0.005 from training on *worse* context. The reason is a mismatch between training and test: a reader that always sees the answer never learns to discount the wrong paragraphs a retriever returns. **Assessment:** the most consistent finding in the competition, with no dissent, and the first one to copy. Always build reader training data with the retriever you will deploy.

**Compressed vector indexes (12th, 17th; contested by 10th, 18th).** Product quantisation stores each vector as a few short codes, which shrinks a 100 GB index to a few GB and blurs the distances. Two teams saw retrieval quality fall and paid for flat search instead. Chan Kha Vu used 96 sub-quantisers, probed 96 of 256 lists and measured recall on questions with known sources before trusting it. **Assessment:** compression is not the culprit; unmeasured compression is. With only 4,000 queries, exact search by matrix multiply avoids the question altogether.

**Proxy metrics from small or easy sets (10th, 13th).** The 200 labelled rows saturate at 0.99, so teams built replacements. kurupical's retrieval benchmark was "not correlated with LB", and kami's 1,000 GPT-3.5 questions showed "no high correlation, but informative". The teams whose local sets worked had 1,000 to 6,000 questions of the same style and used them to choose submissions, not to rank tiny changes. **Assessment:** measure end-to-end answers, not recall alone, and size the set for the effect you want to see.

**Option-order TTA (1st, contested by 5th).** Averaging over rotated option orders cancels position bias. H2O's multiclass models needed it, and even 120 orders did not beat a binary head that has no position bias to begin with. ChattyKids kept it, because packing five rotations behind one shared prefix made it nearly free. **Assessment:** remove the bias in the model if you can; average it out only when the extra passes are cheap.

**Off-the-shelf and tree-based rerankers (12th, 18th).** `bge-reranker-large` lost to TF-IDF, and a LambdaRank GBDT lost to the raw embedding score. Neither had seen hard negatives from the team's own index. Podpall's tuned cross-encoder, which had, was his most valuable component. **Assessment:** budget for reranker training data, or skip the reranker.

**Fine-tuning the embedder (5th; contested by 6th, 14th, 15th).** ChattyKids got nothing from it locally, and H2O could not improve "quickly". The three teams that gained all trained on in-domain pairs and added hard negatives. **Assessment:** worthwhile when you can generate in-domain pairs. The payoff should be largest for small embedders and smallest when several large ones are already fused.

**Verification tricks for unusual questions (2nd).** The masked LM for near-duplicate options and the "None of the above" flag target real error modes, yet they moved the private score by less than a thousandth. **Assessment:** diagnosing the failure was worth more than the fix, because such questions are rare (lytic's probe put "None of the above" near 5%).

## Lessons that transfer

1. **When the questions were written from a corpus, retrieval is the model.** All 17 top-20 writeups were RAG. H2O's ensemble drops from 0.933 to 0.815 without context, and Podpall's reranker outweighed two 70B models.
2. **Read your corpus before you index it.** Seven top-20 teams re-parsed Wikipedia or switched to the rendered cirrussearch dump because the usual parsers dropped the numbers.
3. **Label your own hard negatives.** If you know which passage a question came from, a BLEU threshold over your own retrieval hits gives you reranker training data for free (3rd).
4. **Turn the LLM into a scorer and share the prefix:** binary heads with KV-cache reuse (1st), packed rotations (5th), pairwise reward models (7th).
5. **Cascade by confidence.** All five cascade teams finished in the top seven, and lytic came within 0.0014 of the winner with his LLM reading only the hard 57%.
6. **Let the evidence decide how much context to use.** A threshold relative to the best score (6th) is a two-line replacement for a fixed top-k.
7. **Train on noisy retrieved context, and validate on something harder than you were given.**

Same lens, other levers: [Detect AI Generated Text](/blog/machine-learning/learn-from-kaggle/kaggle-detect-ai-generated-text-solutions), [Prompt Recovery](/blog/machine-learning/learn-from-kaggle/kaggle-llm-prompt-recovery-solutions), [LMSYS Chatbot Arena](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions) and [WSDM Cup Multilingual Arena](/blog/machine-learning/learn-from-kaggle/kaggle-wsdm-cup-multilingual-arena-solutions).

## References

Ranks and scores come from Kaggle's leaderboard API; several writeup titles are a place or two off because a team was removed after the deadline.

**Competition**

- [Overview](https://www.kaggle.com/competitions/kaggle-llm-science-exam)
- [Radek Osmulski's question sets](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/426174)
- [Chris Deotte's 60k training set](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/436383)
- [simjeg on running Platypus2-70B](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/440620)
- [Mohammadreza Banaei's 270k STEM corpus](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/442595)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Team H2O LLM Studio | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446422) · [second post](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446240) | [winning notebook](https://www.kaggle.com/code/ybabakhin/1st-place-team-h2o-llm-studio) · [single model](https://www.kaggle.com/code/ybabakhin/1st-place-single-model-inference) · [PR #449](https://github.com/h2oai/h2o-llmstudio/pull/449) · [training model file](https://github.com/h2oai/h2o-llmstudio/blob/08475e3bbdbf247efdb37be2320da66b5ec74d80/llm_studio/src/models/text_causal_classification_modeling_model.py#L77-L90) | [talk](https://h2o.ai/resources/video/mastering-classification-and-regression-with-llms/) · [slides](https://www.slideshare.net/0xdata/kgm-mastering-classification-and-regression-with-llms-insights-from-kaggle-competitions) |
| 2nd | lytic | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/448256) | [notebook](https://www.kaggle.com/code/sorokin/llm-xgboost-abc?scriptVersionId=145958932) · [Mistral adapter](https://www.kaggle.com/datasets/sorokin/mistral-7b-instruct-v0-1-ctx7-v4) | none found |
| 3rd | Podpall | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446358) | [reranker training](https://www.kaggle.com/code/podpall/3rd-place-reranker-training) · [inference](https://www.kaggle.com/code/podpall/3rd-place-full-inference) | none found |
| 4th | Preferred Scantron | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446307) | [Elasticsearch retrieval](https://www.kaggle.com/code/linshokaku/4th-elasticsearch-retrieval-example) · [ensemble](https://www.kaggle.com/code/yoichi7yamakawa/publish-0-91783-ddp-e150-e120-e113-e107) | [PFN milestones](https://www.preferred.jp/en/company/milestones/) |
| 5th | Preferred ChattyKids | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446293) | [notebook](https://www.kaggle.com/code/zaburo/llm-sience-exam-5th-place-solution) · [source](https://www.kaggle.com/datasets/zaburo/llm-science-exam-5th-solution-source-code) | [video](https://www.youtube.com/watch?v=wB6Be_H-Xkk) |
| 6th | RAG to riches | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/447647) | [repo](https://github.com/rbiswasfc/llm-science-exam) · [inference](https://www.kaggle.com/code/ubamba98/a08-exam-solver?scriptVersionId=145861577) · [retriever data](https://www.kaggle.com/code/conjuring92/retriever-data-prep-v4/notebook) | none found |
| 7th | days | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/447155) | [SFT weights](https://www.kaggle.com/datasets/takashisomeya/llm-science-exam-lora-weights) · [reward-model weights](https://www.kaggle.com/datasets/kashiwaba/llm-science-exam-causallm-rewardmodeling) | [Japanese roundup](https://zenn.dev/yume_neko/articles/7347ba6b081e93) |
| 8th | TT | no writeup | none found | none found |
| 9th | SUSTech BDI | no writeup | none found | none found |
| 10th | kami | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446248) | [notebook](https://www.kaggle.com/code/kami634/11th-solution) | none found |
| 11th | ScienceGPT | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446660) | none found | none found |
| 12th | kaggle is few shot learner | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446301) | [repo](https://github.com/nat-nischw/kaggel-llm-science-exam-2023) · [dataset](https://huggingface.co/datasets/natnitaract/kaggel-llm-science-exam-2023-RAG) | none found |
| 13th | kurupical | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446231) | [repo](https://github.com/kurupical/llm_science) | none found |
| 14th | Maxim Tsygankov | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446484) | [question set](https://www.kaggle.com/datasets/chubasik/kaggle-llm-science-exam-gpt-ac-dataset/) | none found |
| 15th | Life is full of surprise | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446816) | none found | none found |
| 16th | CSP | no writeup | none found | none found |
| 17th | Sadge | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446242) | none found | none found |
| 18th | Chan Kha Vu | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446261) | [notebook](https://www.kaggle.com/code/chankhavu/fork-of-0-92-submission) | none found |
| 19th | steubk | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446395) | [notebook](https://www.kaggle.com/code/steubk/llm-mc-qa-openbook-v3-inf-val-tfidf-db450) | none found |
| 20th | SkyFish Up Up | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/448114) | [notebook](https://www.kaggle.com/code/wuwenmin/llm-science-ensemble-exp-max) | none found |
| 21st | Contextual kagglers | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/contextual-kagglers-21st-place-private-lb-solution) | not searched | not searched |
| 28th | TDK8823 | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/tdk8823-28th-place-solution) | not searched | not searched |
| 30th | sugupoko & u-bex | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/sugupoko-u-bex-31th-place-solution) | not searched | not searched |
| 36th | PhysicsPhriends | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/physicsphriends-37th-place-solution) | not searched | not searched |
| 40th | mipypf | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/mipypf-41st-place-solution-for-the-kaggle-llm-scie) | not searched | not searched |
| 45th | RAG finetuning | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/rag-finetuning-45th-place-solutions-learnings-tria) | not searched | not searched |
| 47th | Onewo | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/onewo-47th-place-solution-simple-method-based-on-o) | not searched | not searched |
| 49th | bobfromjapan | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/bobfromjapan-49th-place-solution) | not searched | not searched |
| 50th | 4 anchors and 1 captain | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/4-anchors-and-1-captain-50th-place-solution-for-th) | not searched | not searched |
| 53rd | "53rd place" post, rank unverified | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446415) | not searched | not searched |
| 54th | CPMP | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446232) | [llm-008-orig](https://www.kaggle.com/code/cpmpml/llm-008-orig) · [llm-008](https://www.kaggle.com/code/cpmpml/llm-008) · [llm-021](https://www.kaggle.com/code/cpmpml/llm-021) | none found |
| 55th | Manuel Paz Pintor | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/manuel-paz-pintor-55th-place-solution) | not searched | not searched |
| 57th | YALICKJ | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/yalickj-how-the-300-validation-dataset-is-generate) | not searched | not searched |
| 64th | One RAG to rule them all / dipamc77 | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/one-rag-to-rule-them-all-64th-place-elasticsearch-) | not searched | not searched |
| 67th | data_smurfs | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/data-smurfs-67th-place-solution-for-the-kaggle-llm) | not searched | not searched |
| 68th | Assorted South American Mammal | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/assorted-south-american-mammal-70th-place-solution) | not searched | not searched |
| 69th | J&J | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/j-j-69th-place-solution-for-the-llm-science-exam-c) | not searched | not searched |
| 76th | Team ZEXEA AI | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/team-zexea-ai-76th-place-solution-stem-wiki-data-f) | not searched | not searched |
| 82nd | Ruslan Guseynov | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/ruslan-guseynov-82th-place-solution-for-the-kaggle) | not searched | not searched |
| 85th | PK/AS | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/pk-as-1st-silver-experts-now-85th-place-solution-0) | not searched | not searched |
| 86th | Husky Language Processing | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/husky-language-processing-kaggle-llmse-86th-place-) | not searched | not searched |
| 95th | Chris Deotte | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/chris-deotte-top-100-solution-fast-rapids-tf-idf-r) | not searched | not searched |
| 112th | SeshuRajuP | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446246) | not searched | not searched |
| 149th | Batman | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/batman-top-6-149-rank-solution-ensembling-techniqu) | not searched | not searched |
| 157th | Try to get a bronze medal | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/try-to-get-a-bronze-medal-161th-place-solution-wit) | not searched | not searched |
| 173rd | Jude Hunt | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/jude-hunt-171st-place-solution-new-kaggle-expert) | not searched | not searched |
| 193rd | Bartley | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/bartley-191st-place-solution) | not searched | not searched |
| 197th | Nikhil John | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/nikhil-john-from-nothing-to-something-a-103-lb-jum) | not searched | not searched |
| 249th | Muj!rush! (titled 264th) | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446291) | not searched | not searched |
| 275th | When In Doubt Choose C (titled 294) | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446257) | [notebook](https://www.kaggle.com/code/kaggleqrdl/pipeline-full) | not searched |
| 317th | Min-Hsien Weng | [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/min-hsien-weng-317th-place-solution-for-the-llm-sc) | not searched | not searched |
| n/a | Disqualified former 10th | [explanation](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446797) | not searched | not searched |

**Code and earlier work**

- [Platypus2-70B with Wikipedia RAG, simjeg](https://www.kaggle.com/code/simjeg/platypus2-70b-with-wikipedia-rag)

**Papers**

- [Think before you speak, pause tokens (Goyal et al., 2023)](https://arxiv.org/abs/2310.02226)

**Related posts on this blog**

- [How Kaggle LLM competitions actually work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [How to Build an Effective RAG System](/blog/machine-learning/large-language-model/how-to-build-effective-rag-system)
- [Debugging LoRA and PEFT](/blog/machine-learning/debugging-training/debugging-lora-and-peft)
- [Prefix Caching and RadixAttention](/blog/machine-learning/model-serving/prefix-caching-and-radixattention)
- [KV Cache in Large Language Models](/blog/machine-learning/large-language-model/kv-cache)
- [Reranker Models](/blog/machine-learning/large-language-model/reranker-models-training-finetuning-case-studies)
- [Reward Modeling](/blog/machine-learning/reinforcement-learning/reward-modeling-from-human-preferences)
- [LLM Detect AI Generated Text](/blog/machine-learning/learn-from-kaggle/kaggle-detect-ai-generated-text-solutions)
- [LLM Prompt Recovery](/blog/machine-learning/learn-from-kaggle/kaggle-llm-prompt-recovery-solutions)
- [LMSYS Chatbot Arena on Kaggle](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions)
- [WSDM Cup Multilingual Chatbot Arena](/blog/machine-learning/learn-from-kaggle/kaggle-wsdm-cup-multilingual-arena-solutions)
