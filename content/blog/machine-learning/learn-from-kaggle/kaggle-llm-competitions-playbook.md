---
title: "The Kaggle LLM competition playbook: which lever to pull first, from three years of winners"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "The capstone of the Learn from Kaggle LLM series: all 40 published competitions with their winner and the lever that decided it, including how ARC Prize 2026 broke the playbook's own prediction, the people who kept winning and what they carried between competitions, a six-question playbook for a new competition, and the honesty habits the series had to learn."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "playbook", "test-time-compute", "synthetic-data", "retrieval", "distillation", "evaluation"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 22
---

> **TL;DR.** Across 24 scored Kaggle LLM competitions from 2023 to 2026, the decisive lever was **data** 7 times, **test-time compute** 6 times, **metric insight** 5 times, **model fit** 4 times and **retrieval** twice; 16 judged hackathons were won on the rubric. The model itself was never the lever on its own. A small set of people placed again and again because they carried a specific artifact from one competition into the next. **The playbook:** read the scorer, find out where the test came from, check whether each test item ships its own examples, check whether answers are checkable, and only then decide between building data and fitting a bigger model. **The honesty rule:** most of a top-20 order is noise, most writeup numbers are self-reported, and every number in a bank needs recomputing. That includes this playbook's own forecasts: it predicted test-time training would be the floor of ARC Prize 2026, and test-time training appeared in 1 of 15 top-20 writeups.

![Decisive lever per scored competition: data 7, test-time compute 6, metric insight 5, model fit 4, retrieval 2](/imgs/blogs/kaggle-llm-competitions-playbook-7.webp)

The figure above is the series in one picture: the five-lever strip from the [orientation post](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work), with one tile per scored competition stacked on the lever that decided it. No column holds a majority. That is the first lesson of three years of Kaggle LLM competitions: there is no default winning recipe, only a default order of questions to ask before you pick one.

This post pulls the 38 other published posts of the series together. It lists every competition with its winner, its winning lever and a link to its post, places them on one timeline, names the people who kept finishing on top and what they reused, turns the pattern into a decision playbook with a rule per lever, a picture of each rule and the competitions behind it, scores the playbook's one checkable forecast against what happened, and closes with the reading habits the series had to adopt to stay honest. It is a synthesis of the series' own verdicts, not a re-analysis: where a number appears, it comes from the linked post, and the linked post traces it to the writeups.

## 1. Every competition on one timeline

**Rule of thumb: the deciding lever moved with the hardware and the benchmark, but metric insight never left.**

![Every published competition by final-submission month and decisive lever; two hollow rings still to come](/imgs/blogs/kaggle-llm-competitions-playbook-8.webp)

Read the lanes left to right. In 2023 and early 2024 the money went to retrieval and data. From mid-2024, on the same two T4s, the edge moved to model fit, then test-time compute took over with AIMO 1 and ARC 2024. In 2025 and 2026 data came back as off-Kaggle synthetic pretraining (ARC 2025) and solver-written traces (Nemotron). The newest tile, ARC 2026, went back to model fit at a new scale: a frontier mixture-of-experts model pruned and quantised onto four L4s so a coding agent could spend more tokens per puzzle.

### Every scored competition, its winner and its lever

| # | Competition (post) | Winner | Lever | Winning move |
|---|---|---|---|---|
| 1 | [LLM Science Exam](/blog/machine-learning/learn-from-kaggle/kaggle-llm-science-exam-solutions) | Team H2O LLM Studio | Retrieval | 30 to 60M-chunk Wikipedia index |
| 2 | [Detect AI Generated Text](/blog/machine-learning/learn-from-kaggle/kaggle-detect-ai-generated-text-solutions) | Udbhav Bamba, Raja Biswas, Nicholas Broad | Data | 160k-row synthetic mix built for diversity |
| 3 | [Prompt Recovery](/blog/machine-learning/learn-from-kaggle/kaggle-llm-prompt-recovery-solutions) | Khoi Nguyen | Metric insight | Optimised against the cosine scorer itself |
| 4 | [PII Data Detection](/blog/machine-learning/learn-from-kaggle/kaggle-pii-data-detection-solutions) | Fold Zero | Data | DeBERTa ensemble on LLM-written essays |
| 5 | [AIMO Progress Prize 1](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-1-solutions) | Numina | Test-time compute | Tool-integrated reasoning, vote over 48 |
| 6 | [LMSYS Chatbot Arena](/blog/machine-learning/learn-from-kaggle/kaggle-lmsys-chatbot-arena-solutions) | BlackPearl (sayoulala) | Model fit | Distilled Llama-3-70B and Qwen2-72B into Gemma-2-9B |
| 7 | [ARC Prize 2024](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2024-solutions) | the ARChitects | Test-time compute | Per-puzzle test-time fine-tuning, 53.5% |
| 8 | [Eedi](/blog/machine-learning/learn-from-kaggle/kaggle-eedi-mining-misconceptions-solutions) | Raja Biswas (MTH 101) | Data | 10.6k synthetic questions |
| 9 | [Santa 2024](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2024-perplexity-puzzle-solutions) | Hamiltonians | Test-time compute | Local search, LLM as cost function |
| 10 | [You Can't Please Them All](/blog/machine-learning/learn-from-kaggle/kaggle-llms-you-cant-please-them-all-solutions) | guoooooooss (three-way tie at 30.010) | Metric insight | Injection essays that split the three judges |
| 11 | [WSDM Cup](/blog/machine-learning/learn-from-kaggle/kaggle-wsdm-cup-multilingual-arena-solutions) | whitefebruary | Model fit | Distillation on a padding-free engine |
| 12 | [AIMO Progress Prize 2](/blog/machine-learning/learn-from-kaggle/aimo-progress-prize-2-published-solutions) | NemoSkills (NVIDIA) | Data | A 5.5M-solution dataset; 34 of 50 |
| 13 | [Drawing with LLMs](/blog/machine-learning/learn-from-kaggle/kaggle-drawing-with-llms-solutions) | new team name | Metric insight | Traced diffusion SVG plus text hidden from OCR |
| 14 | [Konwinski Prize](/blog/machine-learning/learn-from-kaggle/kaggle-konwinski-prize-solutions) | Eduardo Rocha de Andrade | Test-time compute | Reproduction test first, then ship or skip |
| 15 | [Make Data Count](/blog/machine-learning/learn-from-kaggle/kaggle-make-data-count-solutions) | Ali and Kea | Retrieval | Lookups in the label source, F1 0.79732 |
| 16 | [Jigsaw Community Rules](/blog/machine-learning/learn-from-kaggle/kaggle-jigsaw-agile-community-rules-solutions) | Guanshuo Xu | Test-time compute | LoRA on each rule's own test examples |
| 17 | [MAP](/blog/machine-learning/learn-from-kaggle/kaggle-map-student-math-misunderstandings-solutions) | tascj | Model fit | 32B on two T4s via INT8 and layer streaming |
| 18 | [Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions) | Code Golf International | Metric insight | Human golfers; best LLM team 4th |
| 19 | [ARC Prize 2025](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions) | NVARC (NVIDIA) | Data | Off-Kaggle pretraining on synthetic puzzles, 24.03% |
| 20 | [Deep Past](/blog/machine-learning/learn-from-kaggle/kaggle-deep-past-akkadian-translation-solutions) | DataTech Club | Data | Frontier LLMs built ByT5's data, 42.8957 |
| 21 | [AIMO Progress Prize 3](/blog/machine-learning/learn-from-kaggle/kaggle-aimo-progress-prize-3-solutions) | Exalted Joseph (four-way tie at 44.0) | Test-time compute | Inference engineering on gpt-oss-120b |
| 22 | [Nemotron Reasoning](/blog/machine-learning/learn-from-kaggle/kaggle-nvidia-nemotron-reasoning-challenge-solutions) | NullSira | Data | 360,000 solver-traced puzzles, 0.920 |
| 23 | [NeuroGolf 2026](/blog/machine-learning/learn-from-kaggle/kaggle-neurogolf-2026-solutions) | Kaggle Agent | Metric insight | Coding agents vs a log-parameter score |
| 24 | [ARC Prize 2026](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2026-solutions) | Yi-Chia Chen @ Fields Model (ARC-AGI-2, 91.25); Tufa Labs (ARC-AGI-3, 72.56) | Model fit, with test-time compute | Pruned, quantised Flash-Next coding agent |

That is 7 + 6 + 5 + 4 + 2 = 24. ARC 2026 honestly belongs to two levers: the fitting was the hard part, and it existed to buy tokens.

### Every judged hackathon, its winner and what won

| Hackathon (post) | Winner | What won |
|---|---|---|
| [Data Assistants with Gemma, 2024](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-gemini-early-hackathons-winners) | Five category winners, e.g. sitaberete | One visible, checkable extra |
| [Gemini Long Context, 2024](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-gemini-early-hackathons-winners) | Four unranked winners, e.g. FrameCut (kyle1373) | Video in, structured output out |
| [Unlock Global Communication with Gemma](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-gemini-early-hackathons-winners) | Gemma 2 Swahili (Alfaxad Eyembe, Mrina Eliseus) | Fine-tuned Gemma 2 to one language |
| [Gen AI Intensive capstone 2025Q1](/blog/machine-learning/learn-from-kaggle/kaggle-gemini-vibe-coding-and-capstones) | Unranked top 10, e.g. amelnozieres (Gemini Customer Support Agent) | A working Gemini build for one named use |
| [Nano Banana](/blog/machine-learning/learn-from-kaggle/kaggle-gemini-vibe-coding-and-capstones) | Unranked winners, e.g. David Fernandez (The Banana Board) | A live demo of the model's signature feature |
| [OpenAI to Z](/blog/machine-learning/learn-from-kaggle/kaggle-openai-to-z-challenge-winners) | Black Bean | Labelled data behind a classical detector |
| [gpt-oss-20b red-teaming](/blog/machine-learning/learn-from-kaggle/kaggle-gpt-oss-red-teaming-challenge-findings) | Ten unranked Winners, e.g. dawgnation (CoT forgery) | Automated harness plus a control arm |
| [BigQuery AI](/blog/machine-learning/learn-from-kaggle/kaggle-bigquery-ai-hackathon-winners) | Three category 1sts, e.g. David Babu (TriLink) | Sponsor's toolbox for one believable user |
| [Gemma 3n Impact](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-impact-hackathons-winners) | Tommaso Giovannini (Gemma Vision) | A real user plus a working offline build |
| [Vibe Code with Gemini 3 Pro](/blog/machine-learning/learn-from-kaggle/kaggle-gemini-vibe-coding-and-capstones) | Unranked winners, e.g. Halldean (NeuroState) | A public URL a judge can try in two minutes |
| [Tunix Hack](/blog/machine-learning/learn-from-kaggle/kaggle-tunix-hack-reasoning-winners) | Dubai Chewy Cookie (G-RaR) | Rubric-based reward for answers nobody can check |
| [Agents Intensive capstone](/blog/machine-learning/learn-from-kaggle/kaggle-gemini-vibe-coding-and-capstones) | Track 1sts, e.g. NewsPulse AI Agent | Deterministic code and human gates around the model |
| [MedGemma Impact](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-impact-hackathons-winners) | Jane Odum (EpiCast) | LoRA-tuned MedGemma, named user |
| [Measuring Progress Toward AGI](/blog/machine-learning/learn-from-kaggle/kaggle-measuring-agi-cognitive-abilities-winners) | Four Grand Prizes, e.g. MEDLEY-BENCH | Protocol design |
| [Gemma 4 Good](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-impact-hackathons-winners) | GEM-4 (takaki-maeda and team) | A real user plus a working build |
| [Vibe Coding Agents capstone](/blog/machine-learning/learn-from-kaggle/kaggle-gemini-vibe-coding-and-capstones) | Track awards, e.g. MemoryBridge (Ventsislav Asparuhov) | Safety gates around the agent |

The grey lane holds the 16 judged hackathons. A panel, not a scorer, picks the winner, and the series found the same answer in all of them: the rubric is the metric; 0 of 40 [vibe-coding sprint winners](/blog/machine-learning/learn-from-kaggle/kaggle-gemini-vibe-coding-and-capstones) reported a quantitative result. The exceptions had a real measurement inside: labelled data at [OpenAI to Z](/blog/machine-learning/learn-from-kaggle/kaggle-openai-to-z-challenge-winners), an automated harness in 18 of 20 awarded [red-teaming](/blog/machine-learning/learn-from-kaggle/kaggle-gpt-oss-red-teaming-challenge-findings) entries.

The second-order point is about the "most LLM" competitions. In [Santa 2024](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2024-perplexity-puzzle-solutions) the LLM was the objective and classical search won; in [Code Golf](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions) places 1 to 3 went to human golfers and the best LLM-driven team finished 4th, 3,974 points behind 3rd. Being an LLM competition says nothing about whether the LLM is where the points are.

## 2. The people who kept winning, and what they carried

**Rule of thumb: repeat winners do not reuse models; they reuse an artifact and a habit.**

![Recurring top-20 finishes, by person or team, through ARC Prize 2026](/imgs/blogs/kaggle-llm-competitions-playbook-9.webp)

The grid shows the people and teams who finished in the top 20 of at least two competitions, now including ARC Prize 2026. Read across a row and the lever changes almost every time; what stays constant is the craft each one carried.

**Raja Biswas** (Kaggle handle conjuring92) is the clearest case of a data specialist. He won DAIGT with Udbhav Bamba and Nicholas Broad, won [Eedi](/blog/machine-learning/learn-from-kaggle/kaggle-eedi-mining-misconceptions-solutions) solo on 10.6k synthetic questions that Claude 3.5 Sonnet wrote for groups of easily confused misconceptions, placed 4th in [Make Data Count](/blog/machine-learning/learn-from-kaggle/kaggle-make-data-count-solutions) with an NVIDIA team, and 3rd in [Deep Past](/blog/machine-learning/learn-from-kaggle/kaggle-deep-past-akkadian-translation-solutions) with darraghdog on Claude-written drills. Four competitions, three different levers, one habit: when labels are scarce, write more of them.

**tascj and sayoulala** are the model-fit pair. sayoulala won LMSYS by distilling Llama-3-70B and Qwen2-72B into Gemma-2-9B; tascj took 2nd with a rewritten inference engine. In the [WSDM Cup](/blog/machine-learning/learn-from-kaggle/kaggle-wsdm-cup-multilingual-arena-solutions) the winner stacked sayoulala's distillation recipe on tascj's padding-free engine, and 2nd place started from tascj's LMSYS checkpoints. tascj then won [MAP](/blog/machine-learning/learn-from-kaggle/kaggle-map-student-math-misunderstandings-solutions) with one submission in three months. The artifact was the inference engine; the habit was systems work to afford a bigger model.

**Psi (Philipp Singer), Yauhen Babakhin and Pascal Pfeiffer** won Science Exam as Team H2O LLM Studio, took 2nd in [Prompt Recovery](/blog/machine-learning/learn-from-kaggle/kaggle-llm-prompt-recovery-solutions) as Team Danube, and Psi and Pfeiffer placed 5th in LMSYS by fine-tuning from reward models. **Guanshuo Xu** went on to win [Jigsaw](/blog/machine-learning/learn-from-kaggle/kaggle-jigsaw-agile-community-rules-solutions) solo, on craft.

**Eduardo Rocha de Andrade** placed 3rd in Prompt Recovery (beam search against the real scorer), won [Konwinski](/blog/machine-learning/learn-from-kaggle/kaggle-konwinski-prize-solutions) solo by making the model write a reproduction test before touching code, and won [NeuroGolf](/blog/machine-learning/learn-from-kaggle/kaggle-neurogolf-2026-solutions) as part of Kaggle Agent with Giba, Jiwei Liu, Max Jeblick and Chris Deotte. The habit: build something the model cannot fool, then let it work.

**The ARChitects, MindsAI and NVIDIA** own the ARC and AIMO lines. The ARChitects won ARC 2024 at 53.5% and placed 2nd in 2025 at 16.53%; MindsAI scored 55.5 unranked in 2024 and placed 3rd in 2025. Ivan Sorokin was on both NVIDIA winners: NemoSkills in [AIMO 2](/blog/machine-learning/learn-from-kaggle/aimo-progress-prize-2-published-solutions) (34 of 50, by building a 5.5M-solution dataset) and NVARC in ARC 2025 (24.03%).

**ARC Prize 2026** tested whether those artifacts still mattered, and mostly they did not. Tufa Labs, 3rd with MindsAI in 2025, won ARC-AGI-3 at 72.56 and took 2nd on ARC-AGI-2 at 90.00 with an untrained general model. NVIDIA's people came back as nvbanana (CPMP and Darragh, 6th on ARC-AGI-2, the only top-20 writeup still using test-time training) and NVARC3 (3rd on ARC-AGI-3). tascj finished 14th and 13th, the ARChitects 18th on ARC-AGI-3, and members of DataTech Club, the Deep Past winners, 10th and 13th on ARC-AGI-2. The repeat winners kept placing; none won by carrying last year's ARC recipe forward.

![What winners carried forward between competitions](/imgs/blogs/kaggle-llm-competitions-playbook-4.webp)

The lineage figure is the practical version. Each lane is a chain where one competition's open winner became the next one's starting line, so a published artifact becomes the floor. ARC 2025 ranks 4 to 20 were all lightly tuned forks of the ARChitects' 2024 notebook, packed between 5.00 and 6.67; the only three teams above 7% pretrained their own model. Reusing the last winner gets you into the pack, never out of it.

## 3. The decision playbook

**Rule of thumb: ask about the scorer and the test before you ask about the model.**

![The decision playbook: first lever for a new LLM competition](/imgs/blogs/kaggle-llm-competitions-playbook-5.webp)

The tree orders the questions by how cheap they are to answer and how much they decide. Reading the metric's code costs an afternoon and decided five competitions. Finding where the test came from costs a day of forum reading and decided two more.

| If the new competition has... | Pull first | Justified by |
|---|---|---|
| A panel of judges and a weighted rubric | Score yourself against the rubric; ship a working build and one measured number | BigQuery AI, Gemma impact, vibe-coding sprints |
| A learned scorer (embedding cosine, LLM judges, VQA) or an odd formula (bytes, log parameters) | Metric insight: read the implementation, probe it with submissions | Prompt Recovery, You Can't Please Them All, Drawing with LLMs, Code Golf, NeuroGolf |
| A test written from a corpus you can obtain | Retrieval from that corpus | Science Exam (Wikipedia), Make Data Count |
| Labelled examples inside each test item, and no general model that solves them by writing checked code | Test-time training on those examples | ARC 2024, Jigsaw (ARC 2026 broke it; see below) |
| Checkable answers and inference you control | Sample, verify, vote; spend saved seconds on hard items | AIMO 1, AIMO 3, Konwinski |
| Scarce labels, unseen labels or unseen generators | Data: generate rows that look like the hidden test | DAIGT, PII, Eedi, Deep Past, Nemotron |
| Plenty of labels, or a strong open model, and a fixed small box | Model fit: distil, quantise, prune, stream layers | LMSYS, WSDM Cup, MAP, ARC 2026 |

### Each rule, pictured

**The rubric is the metric.** In a judged hackathon nobody runs your model, so the points sit where the rubric puts them. BigQuery AI gave 30 of its 110 points to things that need no model, and the Gemma impact rubrics gave 70 of 100 to impact and the video. Winners built to it: a named user, a working build, one checkable number.

![In a judged hackathon the rubric is the leaderboard: 30 of 110 BigQuery AI points need no model; 70 of 100 Gemma points are impact and video](/imgs/blogs/kaggle-llm-competitions-playbook-10.webp)

**Read the scorer.** When the scorer is a learned model or an odd formula, its implementation is the spec. In You Can't Please Them All the metric paid for three hidden LLM judges disagreeing, so the top three teams wrote "pure" injection essays that split the judges 0-9-9, 9-0-9 and 9-9-0, and all three tied at the 30.010 ceiling. Prompt Recovery, Drawing with LLMs, Code Golf and NeuroGolf were the same move against other scorers.

![Metric insight: essays that split three LLM judges 0-9-9, 9-0-9, 9-9-0 reached the 30.010 ceiling](/imgs/blogs/kaggle-llm-competitions-playbook-11.webp)

**Retrieve from the label source.** If the hidden labels were built from a corpus you can get, the corpus is the model. In Make Data Count, 14 of the 15 top-20 writeups looked their DOIs up in the corpora the labels came from, and the one that did not finished 20th.

![Retrieval from the label source: 14 of 15 top-20 writeups did it; the one that did not finished 20th](/imgs/blogs/kaggle-llm-competitions-playbook-12.webp)

**Train on the test's own examples, unless a general model no longer needs them.** This rule won ARC 2024 (53.5%, a per-puzzle fine-tune) and Jigsaw (each test row carried four labelled comments for its rule). It lost ARC 2026. On the same benchmark and box, the 2026 winner scored 91.25 against 2025's 24.03 with no test-time training: a pruned, quantised Qwen3.8-Flash-Next wrote Python, checked it on the training pairs, and kept what passed. All 15 top-20 ARC-AGI-2 writeups ran that kind of coding agent; one, nvbanana, also used test-time training, blended with Flash-Next. The rule now carries that condition.

![The playbook predicted test-time training would be the floor of ARC 2026; it appeared in 1 of 15 top-20 writeups](/imgs/blogs/kaggle-llm-competitions-playbook-13.webp)

**Verify, then ship or skip.** When answers are checkable, spend compute on checking. The Konwinski metric charged a wrong patch as much as a right one earned, so the winner resolved 9, broke 2 and skipped 109 of 120 issues. AIMO 1 voted over 48 samples; AIMO 3 was won on inference engineering inside a five-hour, one-H100 budget.

![Verify, then ship or skip: the Konwinski winner resolved 9, broke 2 and skipped 109 of 120](/imgs/blogs/kaggle-llm-competitions-playbook-14.webp)

**Build data when labels are scarce.** Make rows that look like the hidden test and filter them independently of the generator. Nemotron is the purest case: one frozen model, a LoRA of rank at most 32, greedy decoding, and NullSira won at 0.920 by writing rule-based solvers and training on 360,000 puzzles with the solvers' own traces.

![Build data when labels are scarce: 360,000 solver-written puzzles with traces won Nemotron at 0.920](/imgs/blogs/kaggle-llm-competitions-playbook-15.webp)

**Fit the biggest model the box allows.** With plenty of labels, a bigger model is the lever, and the box decides how big. On two 16 GB T4s, `GB = params x bits / 8` gives 18 GB for a 9B model at 16 bits and 16 GB for a 32B model at 4 bits, before activations. That arithmetic is why LMSYS distilled into a 9B, MAP streamed 32B layers, and the ARC 2026 winners pruned experts and dropped to 3 and 4 bits until a frontier mixture-of-experts model fit four L4s. MAP adds the second-order lesson: tascj won from 14th on public with one submission in three months, while the top 20 sat inside 0.00171 and seed noise was about 0.002, because he trusted his local validation over the board.

![Model fit on two T4s: GB = params x bits / 8, so a 32B model needs 16 GB at 4 bits before activations](/imgs/blogs/kaggle-llm-competitions-playbook-16.webp)

Budget is a modifier, not a branch. On two 16 GB T4s, model fit is a tax on every lever, which is why [fitting big models in small GPUs](/blog/machine-learning/learn-from-kaggle/kaggle-llm-fitting-big-models-in-small-gpus) mattered even in competitions decided by data. On one H100 (AIMO 3) or four L4s (ARC 2025), test-time compute becomes affordable and the clock replaces memory as the constraint. Data size sets the retrieval stack: millions of candidates behind each query wants a dense index, about 2,587 labels wants an LLM reranker, 8 to 12 candidates wants no retrieval at all, as [RAG under a notebook budget](/blog/machine-learning/learn-from-kaggle/kaggle-llm-rag-under-a-notebook-budget) shows.

Here is the tree as code. It is an illustrative toy, not any team's code, run on the series' own history to check that it reproduces the verdicts:

```python
# Illustrative toy, not any team's code: the decision playbook as a function.
from dataclasses import dataclass

@dataclass
class Comp:
    name: str
    judged: bool = False            # panel of judges instead of a scorer
    readable_scorer: bool = False   # learned scorer or odd formula you can read
    corpus_source: bool = False     # test written from a corpus you can obtain
    ships_examples: bool = False    # each test item carries labelled examples
    checkable: bool = False         # integer, exact grid, or tests that run
    own_inference: bool = True      # False when the host fixes decoding
    scarce_labels: bool = False     # labels scarce, unseen, or generator unseen

def first_lever(c: Comp) -> str:
    if c.judged:          return "the rubric"
    if c.readable_scorer: return "metric insight"
    if c.corpus_source:   return "retrieval"
    if c.ships_examples:  return "test-time compute: train on the test"
    if c.checkable and c.own_inference:
        return "test-time compute: sample, verify, vote"
    if c.scarce_labels:   return "data"
    return "model fit"

history = [
    Comp("Science Exam", corpus_source=True),
    Comp("DAIGT", scarce_labels=True),
    Comp("Prompt Recovery", readable_scorer=True),
    Comp("LMSYS"),
    Comp("ARC 2024", ships_examples=True, checkable=True),
    Comp("Eedi", scarce_labels=True),
    Comp("Konwinski", checkable=True),
    Comp("MAP"),
    Comp("Jigsaw", ships_examples=True),
    Comp("ARC 2025", ships_examples=True, checkable=True),
    Comp("Nemotron", checkable=True, own_inference=False, scarce_labels=True),
    Comp("ARC 2026", ships_examples=True, checkable=True),
]
for c in history:
    print(f"{c.name:16s} -> {first_lever(c)}")
```

```console
Science Exam     -> retrieval
DAIGT            -> data
Prompt Recovery  -> metric insight
LMSYS            -> model fit
ARC 2024         -> test-time compute: train on the test
Eedi             -> data
Konwinski        -> test-time compute: sample, verify, vote
MAP              -> model fit
Jigsaw           -> test-time compute: train on the test
ARC 2025         -> test-time compute: train on the test
Nemotron         -> data
ARC 2026         -> test-time compute: train on the test
```

Ten of twelve match the decisive lever, and both misses are ARC. ARC 2025 says test-time training, and every top-20 team did train on the test, but that was table stakes; the three teams above 7% won on off-Kaggle pretraining data. ARC 2026 is the worse miss, because the toy still answers test-time training and the real answer was a general model fitted to the box. The toy has no input for "an open model now solves these items by writing code", and that is the input that changed. The playbook picks the **first** lever, the one you cannot skip; it cannot see a shift in what the best available model can do.

> Read the scorer, then read the test, then read the box. The model is the last thing you choose.

## 4. Three honesty habits the series had to learn

**Rule of thumb: treat a leaderboard as a measurement with error bars, and a writeup as a claim with a source.**

![Ties and noise bands in the top 20](/imgs/blogs/kaggle-llm-competitions-playbook-6.webp)

**Ties are noise, so say so.** In AIMO 3 ranks 1 to 4 scored 44.0 and ranks 5 to 20 scored 43.5 out of 50, half a problem apart on a notebook scored by running it twice. In Santa 2024, 13 teams hit exactly 246.81784 and the board ordered them by submission time. In You Can't Please Them All, three teams tied at 30.010 and the metric's own sampling ordered them. In ARC Prize 2026, nvbanana and _hans tied at 83.47 on ARC-AGI-2; the leaderboard API lists nvbanana 6th, while the prize table pays _hans as 6th. Its 3rd place sat 10th on public. The [metric exploits and shake-ups](/blog/machine-learning/learn-from-kaggle/kaggle-llm-metric-exploits-and-shake-ups) post simulates how far an identical notebook moves between reruns. Ask what the seed noise was before reading the order; if no one measured it, say so.

**Writeups are claims.** Every hackathon number in this series is the team's own claim that judges never re-ran, and the OpenAI to Z sites are not verified on the ground. A secondary source's 8x A100 claim for LMSYS stayed labelled unverified, and teams with no writeup were never given an invented method.

**Banks make arithmetic errors.** The source banks were wrong often enough that recomputation became a gate:

| Item | Bank or source said | Recomputed |
|---|---|---|
| Konwinski 2nd place score 0.016576 | About 2 correct, 0 wrong | 7 right, 5 wrong, 108 skipped: $(7 - 5 - 108/10{,}000)/120 = 0.0165767$ |
| Nemotron contribution awards | 8 Sparks | The allocation sums to 12 |
| ARC 2025 MindsAI | 15.42 private (writeup) | 12.64 private, 15.42 was public (API) |
| Gemma language-tuning winners | Swahili scores in the bank | Wrong; the top-20 file corrected them |
| "N of M" technique counts | Top-20 summary lines | Off by one in three Wave 1 posts; recounted from the matrix cells |

The Konwinski row is worth checking yourself: 2 right and 0 wrong gives $(2 - 0 - 118/10{,}000)/120 = 0.016568$, which does not display as 0.016576. Before you build on a forum claim, recompute it from its own inputs.

## 5. The forecast, scored, and what is still to come

When this post first shipped, three rings in the timeline were hollow, each with a checkable forecast. One has closed, and its forecast was wrong.

**ARC Prize 2026: the prediction failed.** The playbook said ARC 2026 was a sequel, so last year's test-time training and pretraining would be the floor, and some second lever would decide. Test-time training appears in 1 of 15 top-20 ARC-AGI-2 writeups. Pretraining a small specialist, the move that separated the 2025 podium from the pack, was a route at least five top-20 teams tried, and it stalled between about 30 and 37. The floor was not last year's recipe; it was not on the board. What won was a Python coding agent on Qwen3.8-Flash-Next, a general open model, cut down until it fit four L4s and served fast enough to spend many tokens per puzzle. Yi-Chia Chen @ Fields Model won ARC-AGI-2 at 91.25, four teams crossed the 85% Grand Prize line, and Tufa Labs won ARC-AGI-3 at 72.56 with the same model family.

The reason the forecast failed is worth more than the forecast. The playbook reasons from the scorer, the test and the box, and ARC 2026 had the same shape as ARC 2025. What changed was outside the competition: an open model good enough at writing and checking code arrived, and every lever reorganised around fitting it. Before forecasting a sequel, check what new open models fit the box.

> **Still to come in this series** (titles only; each post will be drafted after its competition closes and its writeups are fetched):
> - **Name That LLM**: final submission 2027-01-13.

One of the two hollow rings left in the timeline has since closed: the [Gemma 4 Developer Agent post](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-4-developer-agent-solutions) is out. The top three tied at 13 of 58 private tasks, at least two of them on public notebooks, and the preliminary first place was disqualified for tampering with the grader. Name That LLM asks which of 18 frontier LLMs wrote a passage, a fingerprinting sequel to DAIGT, and on this series' record that points at data first. After ARC 2026 the forecast comes with its caveat attached: if a strong open model can already tell the 18 apart, fitting it to the box may matter more than any data you build.

## When to reach for this playbook, and when not to

Reach for it when a competition, or a production problem shaped like one, has a fixed compute box, a hidden evaluation set and a metric you did not design. Start with the tree, then read the technique post for the lever it picks: [synthetic data](/blog/machine-learning/learn-from-kaggle/kaggle-llm-synthetic-data-as-the-edge), [test-time compute](/blog/machine-learning/learn-from-kaggle/kaggle-llm-test-time-compute-playbook), [LLMs as classifiers](/blog/machine-learning/learn-from-kaggle/kaggle-llm-as-classifier-fine-tuning-recipes), [model fit](/blog/machine-learning/learn-from-kaggle/kaggle-llm-fitting-big-models-in-small-gpus), [retrieval](/blog/machine-learning/learn-from-kaggle/kaggle-llm-rag-under-a-notebook-budget) or [metric exploits](/blog/machine-learning/learn-from-kaggle/kaggle-llm-metric-exploits-and-shake-ups).

Do not reach for it to pick a frontier model, to rank people, or to treat a 24-competition tally as a law; the one forecast it made about a sequel was wrong. Each lever was assigned by reading writeups, not by ablation, and several competitions were decided by two levers at once. Some winning moves (a metric token, a leak, hidden text for a judge) are lessons about evaluation design, not recipes to copy into production.

## References

**Competition**

Scored competitions, in timeline order:

- [Kaggle - LLM Science Exam](https://www.kaggle.com/competitions/kaggle-llm-science-exam)
- [LLM - Detect AI Generated Text (DAIGT)](https://www.kaggle.com/competitions/llm-detect-ai-generated-text)
- [LLM Prompt Recovery](https://www.kaggle.com/competitions/llm-prompt-recovery)
- [The Learning Agency Lab: PII Data Detection](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data)
- [AI Mathematical Olympiad Progress Prize 1](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize)
- [LMSYS Chatbot Arena Human Preference Predictions](https://www.kaggle.com/competitions/lmsys-chatbot-arena)
- [ARC Prize 2024](https://www.kaggle.com/competitions/arc-prize-2024)
- [Eedi: Mining Misconceptions in Mathematics](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics)
- [Santa 2024](https://www.kaggle.com/competitions/santa-2024)
- [LLMs - You Can't Please Them All](https://www.kaggle.com/competitions/llms-you-cant-please-them-all)
- [WSDM Cup: Multilingual Chatbot Arena](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena)
- [AI Mathematical Olympiad Progress Prize 2](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2)
- [Drawing with LLMs](https://www.kaggle.com/competitions/drawing-with-llms)
- [Konwinski Prize](https://www.kaggle.com/competitions/konwinski-prize)
- [Make Data Count: Finding Data References](https://www.kaggle.com/competitions/make-data-count-finding-data-references)
- [Jigsaw: Agile Community Rules Classification](https://www.kaggle.com/competitions/jigsaw-agile-community-rules)
- [MAP: Charting Student Math Misunderstandings](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings)
- [Google Code Golf Championship 2025](https://www.kaggle.com/competitions/google-code-golf-2025)
- [ARC Prize 2025](https://www.kaggle.com/competitions/arc-prize-2025)
- [Deep Past Initiative Machine Translation](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation)
- [AI Mathematical Olympiad Progress Prize 3](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3)
- [NVIDIA Nemotron Model Reasoning Challenge](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge)
- [NeuroGolf 2026](https://www.kaggle.com/competitions/neurogolf-2026)
- ARC Prize 2026: [ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2), [ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3), [paper track](https://www.kaggle.com/competitions/arc-prize-2026-paper-track)

Judged hackathons:

- BigQuery AI: [overview](https://www.kaggle.com/competitions/bigquery-ai-hackathon), [winners and judging process](https://www.kaggle.com/competitions/bigquery-ai-hackathon/discussion/612730)
- Gen AI Intensive Course Capstone 2025Q1: [overview](https://www.kaggle.com/competitions/gen-ai-intensive-course-capstone-2025q1)
- Agents Intensive Capstone Project: [overview](https://www.kaggle.com/competitions/agents-intensive-capstone-project)
- Vibe Coding Agents Capstone Project: [overview](https://www.kaggle.com/competitions/vibecoding-agents-capstone-project)
- Gemma 3n Impact Challenge: [overview](https://www.kaggle.com/competitions/google-gemma-3n-hackathon), [winners](https://www.kaggle.com/competitions/google-gemma-3n-hackathon/discussion/657756)
- MedGemma Impact Challenge: [overview](https://www.kaggle.com/competitions/med-gemma-impact-challenge), [winners](https://www.kaggle.com/competitions/med-gemma-impact-challenge/discussion/685002)
- Gemma 4 Good Hackathon: [overview](https://www.kaggle.com/competitions/gemma-4-good-hackathon), [winners](https://www.kaggle.com/competitions/gemma-4-good-hackathon/discussion/736681)
- Nano Banana: [overview](https://www.kaggle.com/competitions/banana), [winners](https://www.kaggle.com/competitions/banana/discussion/609783)
- Gemini 3: [overview](https://www.kaggle.com/competitions/gemini-3), [winners](https://www.kaggle.com/competitions/gemini-3/discussion/684102)
- OpenAI to Z Challenge: [overview](https://www.kaggle.com/competitions/openai-to-z-challenge), [winners](https://www.kaggle.com/competitions/openai-to-z-challenge/discussion/602618)
- Red-Teaming Challenge, OpenAI gpt-oss-20b: [overview](https://www.kaggle.com/competitions/openai-gpt-oss-20b-red-teaming), [winners and host findings](https://www.kaggle.com/competitions/openai-gpt-oss-20b-red-teaming/discussion/608537)
- Google Tunix Hackathon: [overview](https://www.kaggle.com/competitions/google-tunix-hackathon), [winners with host reasons](https://www.kaggle.com/competitions/google-tunix-hackathon/discussion/691572)
- Measuring Progress Toward AGI, Cognitive Abilities: [overview](https://www.kaggle.com/competitions/kaggle-measuring-agi), [winners](https://www.kaggle.com/competitions/kaggle-measuring-agi/discussion/724918)
- Data Assistants with Gemma (2024): [overview](https://www.kaggle.com/competitions/data-assistants-with-gemma), [winners](https://www.kaggle.com/competitions/data-assistants-with-gemma/discussion/499090)
- Gemini Long Context (2024): [overview](https://www.kaggle.com/competitions/gemini-long-context), [winners](https://www.kaggle.com/competitions/gemini-long-context/discussion/552419)
- Unlock Global Communication with Gemma (2024): [overview](https://www.kaggle.com/competitions/gemma-language-tuning), [winners](https://www.kaggle.com/competitions/gemma-language-tuning/discussion/575770)

**Writeups by rank**

The writeups the prose names, grouped by competition. Every competition post linked above carries its full list.

- LLM Science Exam, 1st, Team H2O LLM Studio: [writeup](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446422)
- DAIGT, 1st, Udbhav Bamba, Raja Biswas, Nicholas Broad: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/473295)
- DAIGT, 2nd, Guanshuo Xu: [writeup](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470395)
- Prompt Recovery, 1st, Khoi Nguyen: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494343)
- Prompt Recovery, 2nd, Team Danube: [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494497)
- Prompt Recovery, 3rd, prompt = "don't say anything": [writeup](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494621)
- PII Data Detection, 1st, Fold Zero: [writeup](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497374)
- AIMO 1, 1st, Numina: [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/numina-numina-1st-place-solution)
- LMSYS, 1st, BlackPearl (sayoulala): [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527629)
- LMSYS, 2nd, [Rist] pref (tascj): [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527685)
- LMSYS, 5th, Team Danube: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527669)
- LMSYS, 16th, Chris Deotte: [writeup](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527596)
- ARC Prize 2024, 1st, the ARChitects: [solution paper](https://github.com/da-fr/arc-prize-2024/blob/main/the_architects.pdf)
- Eedi, 1st, MTH 101 (Raja Biswas): [writeup](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/mth-101-1st-place-detailed-solution)
- Santa 2024, 1st, Hamiltonians: [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/hamiltonians-1st-place-solution)
- You Can't Please Them All, 1st, guoooooooss: [writeup](https://www.kaggle.com/competitions/llms-you-cant-please-them-all/discussion/566372)
- WSDM Cup, 1st, whitefebruary: [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/569902)
- WSDM Cup, 2nd, zhudong1949: [writeup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567948)
- AIMO 2, 1st, NemoSkills (NVIDIA): [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/writeups/nemoskills-1st-place-solution-nemoskills)
- Drawing with LLMs, 1st: [writeup](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581027)
- Konwinski Prize, 1st, Eduardo Rocha de Andrade: [writeup](https://www.kaggle.com/competitions/konwinski-prize/writeups/eduardo-rocha-de-andrade-1st-place-solution-write-)
- Konwinski Prize, 2nd, Camaro: [writeup](https://www.kaggle.com/competitions/konwinski-prize/writeups/camaro-public-2nd-place-solution)
- Make Data Count, 1st, Ali / Kea: [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606853)
- Make Data Count, 4th, NVIDIA team (Raja Biswas): [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606921)
- Jigsaw, 1st, Guanshuo Xu: [writeup](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/1st-place-solution)
- MAP, 1st, tascj: [writeup](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/1st-place-solution)
- Code Golf, 1st, Code Golf International: [writeup](https://www.kaggle.com/competitions/google-code-golf-2025/writeups/cgi)
- Code Golf, 2nd, jailctf merger: [writeup](https://www.kaggle.com/competitions/google-code-golf-2025/writeups/solution)
- Code Golf, 3rd, ox jam!: [writeup](https://www.kaggle.com/competitions/google-code-golf-2025/writeups/3rd-place-submission-ox-jam)
- Code Golf, 4th, FuunAgent: [writeup](https://www.kaggle.com/competitions/google-code-golf-2025/writeups/parallel-sampling-rule-based-prompt-generation)
- ARC Prize 2025, 1st, NVARC: [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/nvarc)
- ARC Prize 2025, 2nd, the ARChitects: [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/the-architects-solution-2025)
- ARC Prize 2025, 3rd, MindsAI & Tufa Labs: [writeup](https://www.kaggle.com/competitions/arc-prize-2025/writeups/mindsai-and-tufa-labs-arc-prize-2025-solution)
- Deep Past, 1st, DataTech Club: [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684353)
- Deep Past, 3rd, How I Learned to Stop Worrying (Raja Biswas with darraghdog): [writeup](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684425)
- AIMO 3, 1st, Exalted Joseph: [writeup](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/1st-place-solution-for-the-aimo3-competition)
- Nemotron, 1st, NullSira: [writeup](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/1st-place-solution)
- NeuroGolf, 1st, Kaggle Agent: [writeup](https://www.kaggle.com/competitions/neurogolf-2026/writeups/1st-place-kaggle-agent)
- ARC Prize 2026, ARC-AGI-2, 1st, Yi-Chia Chen @ Fields Model: [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-2nd-place-engineering-reasonin)
- ARC Prize 2026, ARC-AGI-2, 2nd, and ARC-AGI-3, 1st, Tufa Labs: [ARC-AGI-2 writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/general-approaches-now-beat-domain-specific-tricks), [ARC-AGI-3 writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-tricks)
- ARC Prize 2026, ARC-AGI-2, 3rd, I have an overfitting problem: [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/qwen3-8-flash-next-agent-w-bad-luck)
- ARC Prize 2026, ARC-AGI-2, 6th, nvbanana (the one top-20 writeup with test-time training): [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-3rd-place-solution)
- ARC Prize 2026, ARC-AGI-3, 3rd, NVARC3: [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-nvidia-team-solution)

**Code**

- ARC Prize 2024, 1st, the ARChitects: [da-fr/arc-prize-2024](https://github.com/da-fr/arc-prize-2024)
- LMSYS, 1st, BlackPearl (sayoulala): [shyoulala/LMSYS_BlackPearl](https://github.com/shyoulala/LMSYS_BlackPearl)
- LMSYS, 2nd, tascj: [tascj/kaggle-lmsys-chatbot-arena](https://github.com/tascj/kaggle-lmsys-chatbot-arena)
- MAP, 1st, tascj: [tascj/kaggle-map-charting-student-math-misunderstandings](https://github.com/tascj/kaggle-map-charting-student-math-misunderstandings)
- ARC Prize 2026, ARC-AGI-2, 1st, Yi-Chia Chen @ Fields Model: [ycchen-tw/ARC-Forge-2026](https://github.com/ycchen-tw/ARC-Forge-2026)
- ARC Prize 2026, Tufa Labs: [Tufalabs/arc-prize-2026](https://github.com/Tufalabs/arc-prize-2026)
- LLM Science Exam, 1st, Team H2O LLM Studio: [h2oai/h2o-llmstudio PR #449](https://github.com/h2oai/h2o-llmstudio/pull/449)

**Papers and other sources**

- ARC Prize 2025, 2nd, the ARChitects: [solution report](https://lambdalabsml.github.io/ARC2025_Solution_by_the_ARChitects/)
- ARC Prize 2025, 3rd, MindsAI & Tufa Labs: [solution PDF](https://github.com/jcole75/arc_2025_mindsai/blob/main/MindsAI_Tufa_Labs_2025_Solution.pdf)
- ARC Prize: [ARC Prize 2026 results and analysis](https://arcprize.org/blog/arc-prize-2026-results-analysis)
- Yi-Chia Chen @ Fields Model, ARC Prize 2026: [report](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/paper.pdf)
