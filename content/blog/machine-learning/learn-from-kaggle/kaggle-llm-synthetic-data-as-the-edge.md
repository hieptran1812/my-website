---
title: "Synthetic data as the edge: how Kaggle LLM winners generated data that matched a test they could not see"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "A cross-competition synthesis of every published Kaggle LLM writeup that generated data: 286 writeups and hackathon projects across 36 competitions and hackathons. Which generator winners chose, how they bought diversity, planted labels, injected noise, read scanned books, back-translated, filtered, soft-labelled, distilled traces, augmented at test time, staged and validated synthetic data, and when it did not help."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "synthetic-data", "data-generation", "distribution-shift", "data-augmentation", "filtering", "curriculum", "distillation", "back-translation"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 23
---

> **TL;DR.** In Kaggle's LLM competitions the team that won was usually the team whose *training data* looked most like a hidden test set nobody could see. The model was a commodity; the data was not. Winners picked a generator that wrote like the test, generated where their model was confused, let programs write answers that could be computed, let LLMs *read* data out of scanned books, put the test's noise on both classes, filtered every row with something independent of the generator, re-labelled generated rows with a teacher, and trained broad first and target-like last. Where nobody trained (AIMO 3), it decided nothing.

![One generator's cluster misses the hidden test region; many generators surround it](/imgs/blogs/kaggle-llm-synthetic-data-as-the-edge-1.webp)

The picture above is the mental model. You never see the hosts' generator; you see a training file that is too small, too clean or from the wrong prompts. One generator at any scale lands in one place; many generators, decoding settings and kinds of noise surround the region.

This is a technique post in the [Learn from Kaggle LLM series](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work). I went through every competition's writeup synthesis and kept each writeup that generated data: rows written by an LLM, rows from a program, traces distilled from a stronger model, pairs an LLM read out of documents, back-translations, augmentations that create new rows, and teacher labels on generated rows. **I found 286 writeups that used synthetic data: 224 in ranked competitions (8 of them NeuroGolf teams that generated cases for validation only, and 2 Santa 2024 surrogates that are borderline), 7 red-teaming findings and 55 hackathon winners. All 286 are covered.** Those that shaped a technique get a paragraph, the rest a line in the roll call, and all are linked in the References. Code Golf, Konwinski and NeuroGolf had no synthetic *training* data; AIMO 2's writeups are not described in enough detail to tell.

## 1. Why the training file is never enough

The labelled data never covered what the private leaderboard would ask.

- **DAIGT** (detect AI-written essays): training covered 2 of 7 prompts and was "nearly all" human; the hidden test had other prompts, unknown generators and injected character noise.
- **PII Data Detection**: 6,807 training essays, only 945 (about 14%) with any PII.
- **Eedi**: about 2,587 misconceptions to rank, and "most misconceptions appear only once in train".
- **LLM Science Exam** and **Prompt Recovery**: almost no training data at all.
- **ARC 2024**: 400 public training tasks, which the winners called too few.
- **Deep Past**: roughly 1,500 translated documents, with tens of thousands more locked in scanned books.
- **Nemotron**: 9,500 labelled puzzles, and you shipped only a LoRA adapter, so every skill had to be taught through training traces.

So the winners' first question was not "which backbone" but "what does the hidden test look like, and how do I manufacture rows near it".

## 2. The competitions side by side

| Competition | Team | Hidden-test gap | Synthetic move | Measured |
|---|---|---|---|---|
| DAIGT | 1st, Bamba, Biswas, Broad | Unknown generators, noise | 160k mix from many LLM families plus attacks | AUC 0.987824 |
| PII | 1st Fold Zero; 9th nbroad | Rare PII | Mixtral essays with planted PII | nbroad's set "by far the most useful" |
| Eedi | 1st, MTH 101 | Unseen labels | Claude questions for confusable clusters | +0.044 from teacher labels |
| MAP | 2nd, 7th | Label noise ceiling | 80k (2nd), ~50k of ~200k (7th) explanations | +0.002 to +0.005 (7th) |
| Science Exam | 1st, H2O LLM Studio | No training set | GPT-3.5 MCQs from Wikipedia | Quantity "mattered little" |
| Prompt Recovery | 3rd | No training set | Gemini/GPT-3.5 prompts, Gemma rewrites | Breakthrough to 0.62 |
| LMSYS, WSDM | 1st, 2nd | Few labelled preferences | Generated pairs, teacher soft labels | 0.708 to 0.716 (WSDM 2nd) |
| AIMO 1 | 1st, Numina | Olympiad problems | ~60k GPT-4 tool-integrated traces | 8 to 16 to 27 of 50 |
| AIMO 3 | top 5 | None addressed by data | No training: 0 of 5 | Ties at 44.0 and 43.5 |
| ARC 2024 | 1st, the ARChitects | 400 tasks too few | Re-ARC plus ARC-Heavy: 531,318 examples | 53.5% private |
| ARC 2025 | 1st, NVARC | Harder ARC-AGI-2 | 103,253 puzzles kept by program agreement | 24.03% |
| Deep Past | 1st DataTech Club; 3rd | Data locked in scans | Gemini reads page images; ~150k Claude drills | +3.5 from continued pre-training (5th) |
| Nemotron | 1st, NullSira | Skill must live in a LoRA | 360,000 puzzles with solver traces, no LLM | 0.920 |

By competition (filled: the winner used it; half: another top-20 team):

![Matrix of ten competitions by seven synthetic-data strategies](/imgs/blogs/kaggle-llm-synthetic-data-as-the-edge-2.webp)

And by team, for the 16 pipelines that shaped a technique:

![An LLM wrote rows in 14 of 16 pipelines; two-stage training is the next most common at 8](/imgs/blogs/kaggle-llm-synthetic-data-as-the-edge-7.webp)

An LLM wrote rows in 14 of the 16; "broad first, target last" follows at 8, independent filters and teacher soft labels at 5 each. The rare columns (documents, traces, test-time augmentation) are rare because few competitions demanded them.

## 3. Choosing the generator

Which model writes the data? The one whose *output looks like the test*, not the one with the best benchmark.

![Four generator choices, each matched to what the hidden test looks like](/imgs/blogs/kaggle-llm-synthetic-data-as-the-edge-8.webp)

**Base beats instruct when the test is not chat.** In DAIGT, Hao Mei (7th) generated only with base Falcon-7B, Mistral-7B and Llama-2-7B, arguing the hosts' samples lacked chat formatting; SlimPajama data took his DeBERTa-v3-base from 0.875 to 0.920 private. Uesugi Erii (12th) and RB (13th) fine-tuned mimic generators and saw quality drop; RB's diagnosis was that she used Mistral-7B-*Instruct* while 2nd used base models.

**Fine-tune the generator on the target domain.** Guanshuo Xu (DAIGT 2nd) fine-tuned LLMs on student essays with H2O LLM Studio "down to citations and typos". Yusuke Nakayama (PII 6th) was the only top-20 PII team to fine-tune its generator: Mistral-7B-Instruct mapped a tool name, the essay's PII and the hosts' instruction to an essay, 1,722 of them.

**Use a frontier model where reasoning is the label.** Eedi needed a model that understands *why* a student is wrong; 18 of its 30 writeups generated data, mostly with Claude, GPT-4o or Gemini. AIMO 1's two prize-winning trainers, Numina and CMU_MATH, both fine-tuned on GPT-4-written solutions; CMU_MATH kept only those that reached the correct answer.

**Use no LLM at all when a program can write the answer** (section 5), and **use the LLM as a reader, not a writer**, when the data already exists in documents (section 6).

## 4. Diversity, and generating at the decision boundary

**Surround the unknown.** The DAIGT winners built their mix round by round, each round plugging a gap: human text from all 15 PERSUADE prompts, generated text from proprietary, open and PERSUADE-fine-tuned LLMs, and decoding diversity (contrastive search, typical_p, high temperature, large top-k, rewrites, fill-in-the-blank). James Day's forum thread made the point with a number: a DeBERTa at roughly 0.75 to 0.80 reached 0.958 to 0.963 with about 500k Pile continuations from 12 LLMs. In The Arena (LMSYS 3rd) had diverse open LLMs answer lmsys-chat-1m prompts for 500k+ pairs; zhudong1949 (WSDM 2nd) used 13 models.

![Generated questions placed where two misconception clusters overlap](/imgs/blogs/kaggle-llm-synthetic-data-as-the-edge-9.webp)

**Generate for the decision boundary, not the label.** Raja Biswas (Eedi 1st, also on the DAIGT-winning team) clustered misconceptions his retriever and rankers confused on validation, then had Claude write 5 new, harder questions per cluster from 4 to 5 references. The model trains on exactly the distinctions it was getting wrong. takoi & charmq & kami (Eedi 4th) aimed Qwen2.5-72B at unseen misconceptions (about 8,000 MCQs, 2,500 used, about +0.01 private); looking for remote job (MAP 2nd) had five model families write 80k explanations for more than 30 rare labels. The prompt = "don't say anything" team (Prompt Recovery 3rd) balanced its generated prompts with HDBSCAN clusters and called paraphrases plus clustering its breakthrough to 0.62.

**Mix seeds to reach harder regions.** NVARC (ARC 2025 1st) described 716 ARC-AGI-2 training puzzles with gpt-oss-120b, then mixed pairs of summaries into 266,593 new, harder descriptions. Mixing moves outward from the seeds without leaving the task.

## 5. Programs as generators

When the answer can be computed, a program is a generator with a perfect answer key.

![A program samples a hidden rule, renders the puzzle and writes the solver trace](/imgs/blogs/kaggle-llm-synthetic-data-as-the-edge-10.webp)

NullSira (Nemotron 1st) fitted statistics from `train.csv`, sampled a prompt structure, instantiated a hidden rule and attached a rule-based solver trace: 220,000 samples (890.1M tokens) plus a 140,000-sample continuation pool, "not LLM-written". Victor Li (2nd) reverse-engineered the generators and trained on 57,600 purely synthetic examples, freeing all of `train.csv` for validation. Domdolus Tolus (5th) ran an "infinite" generator per puzzle family, about 2 billion tokens, and moved validation from 79.0 to 90.4. All 12 Nemotron writeups trained on solver traces. In ARC, Re-ARC's generators fed the ARChitects, and Lashen Learning (ARC 2026, 25th) trained Qwen3.5 on 17,470 tasks from a verified generator.

Programs also plant labels in otherwise natural text. In PII, Faker fills generated essays with fake names, emails and URLs:

![An essay with planted fake PII and a famous quote marked as not PII](/imgs/blogs/kaggle-llm-synthetic-data-as-the-edge-12.webp)

The Llama3 70B team (PII 4th) wrote about 4,600 essays with Llama-3-70B and Mixtral and Faker PII; nbroad (9th) added the opposite, famous quotes and URL phrases that are *not* PII, and swapped all names every epoch so the model could not memorise them.

## 6. The LLM as a reader, and back-translation

Deep Past's winner, DataTech Club, dropped `train.csv` and let Gemini-3.0-pro read page images of scholarly books into sentence pairs, translating German and Turkish commentary to English. 23 of the 38 Deep Past writeups built training data with an LLM or vision model.

![The LLM reads pages a human already translated: 14.5k to about 95k pairs, and 23 of 38 writeups used an LLM](/imgs/blogs/kaggle-llm-synthetic-data-as-the-edge-11.webp)

Wisdom and Vitaly (4th) extracted 14.5k pairs with Gemini 3.1 Flash, Eleftheria 14 (9th) about 95k, Luke Li (31st) about 510k with DeepSeek-OCR 2. The same reading move appeared in Make Data Count, where an NVIDIA team (4th) had a tool-calling agent label open-access articles to warm up Qwen2.5 (about +0.02).

![Back-translation: real English sentences become synthetic Akkadian sources](/imgs/blogs/kaggle-llm-synthetic-data-as-the-edge-15.webp)

Back-translation borrows the target side and generates the source. ebi & okumura (Deep Past 5th) back-translated 10k Qwen3.5-27B sentences into Akkadian; adding synthetic data moved private 39.8 to 40.7, but scaling 10k to 100k gave -0.1 public and +0.3 private.

## 7. Noise injection: make the shortcut uninformative

DAIGT is the cleanest case. Typos were the easiest signal: students make them, LLMs do not, and a 14-line typo counter scored 0.714. Then the hosts injected character-level noise into the test, so generated essays carried typos too, and any model that had learned "typo means human" was wrong in a systematic direction.

![Typos as signal in train, as injected noise in test, and on both classes after the fix](/imgs/blogs/kaggle-llm-synthetic-data-as-the-edge-3.webp)

Removing the noise was the riskier bet: 8th and 12th reported spell-checking hurt, and LLMLab's deobfuscation (9th) gave +0.006 public and -0.001 private. Training through it won. Ertugrul & Chase (4th) injected random typos into 30% of generated essays; the winners applied character delete, insert and swap, back-translation and capitalisation attacks to a random subset. The toy below is illustrative, not any team's code:

```python
# Illustrative toy, not any team's code: put noise on BOTH classes so it stops carrying the label.
import random

def add_typos(text: str, rate: float, rng: random.Random) -> str:
    """Randomly insert, delete or replace letters, like a character-level obfuscation."""
    out = []
    for ch in text:
        r = rng.random()
        if ch.isalpha() and r < rate / 3:
            continue                                          # delete
        if ch.isalpha() and r < 2 * rate / 3:
            out.append(rng.choice("abcdefghijklmnopqrstuvwxyz"))  # replace
            continue
        out.append(ch)
        if ch.isalpha() and r < rate:
            out.append(rng.choice("abcdefghijklmnopqrstuvwxyz"))  # insert
    return "".join(out)

def noisy_share(rows, label):
    return sum(t != c for t, c, y in rows if y == label) / sum(y == label for _, _, y in rows)

rng = random.Random(0)
clean = "Students should have more choice in their classes because it helps them learn."
rows = []
for i in range(1000):
    y = i % 2                       # 1 = generated, 0 = human
    if y == 0:
        text = add_typos(clean, 0.03, rng)                # humans make typos
    else:
        text = add_typos(clean, 0.03, rng) if rng.random() < 0.30 else clean  # 30% of generated
    rows.append((text, clean, y))

before = [(c if y else t, c, y) for t, c, y in rows]   # generated essays left clean
print(f"human essays with a typo:              {noisy_share(rows, 0):.2f}")
print(f"generated with a typo, no augmentation: {noisy_share(before, 1):.2f}")
print(f"generated with a typo, 30% augmented:  {noisy_share(rows, 1):.2f}")
```

```console
human essays with a typo:              0.88
generated with a typo, no augmentation: 0.00
generated with a typo, 30% augmented:  0.22
```

With 30% of generated rows noised, about a fifth of generated essays carry a typo, so the "human" flag stops being a certainty. Find the shortcut the test will break, and put it on both sides of the label.

## 8. Filtering: the generator is not the judge

A wrong answer key is expensive: the model learns it with full confidence. Strong pipelines put something *independent of the generator* between generation and training.

![NVARC's program-agreement funnel and Eedi 1st place's similarity dedup zones](/imgs/blogs/kaggle-llm-synthetic-data-as-the-edge-4.webp)

**Agreement between independent programs.** NVARC went from 266,593 mixed summaries to 126,901 puzzles with a working input generator, then to 103,253 where independently written output programs agreed. nvbanana (ARC 2026, 6th) required three agreeing programs over about 6M puzzles. Agreement is not proof, but it is cheap:

```python
# Illustrative toy, not NVARC's code: keep a synthetic puzzle only if
# independently written output programs agree on every generated input.
import random

def gen_input(rng):                      # the "input generator" an LLM would write
    return [rng.randint(0, 9) for _ in range(rng.randint(3, 8))]

# Three candidate programs for the same description: "reverse the row, then add 1 mod 10".
def prog_a(row): return [(x + 1) % 10 for x in reversed(row)]
def prog_b(row): return [(row[-1 - i] + 1) % 10 for i in range(len(row))]
def prog_c(row): return [(x + 1) % 10 for x in row[::-1]][:-1] + [row[0]]  # off-by-one: no +1 on last cell

def agree(programs, trials=50, seed=0):
    rng = random.Random(seed)
    for _ in range(trials):
        row = gen_input(rng)
        outs = {tuple(p(row)) for p in programs}
        if len(outs) > 1:
            return False
    return True

print("a + b agree:", agree([prog_a, prog_b]))     # keep the puzzle, the answer key is trusted
print("a + c agree:", agree([prog_a, prog_c]))     # drop it rather than teach a wrong answer
```

```console
a + b agree: True
a + c agree: False
```

**A different model as judge.** Eedi's winner had GPT-4o score 0 to 10 how logically each misconception leads to the wrong answer, and deduplicated Claude's invented misconceptions by embedding similarity: at least 0.995 is the same label, 0.95 to 0.995 dropped as ambiguous, below is new. CQYR (Eedi 2nd) had gpt-4o-mini drop rows scoring 2 or less out of 5; kyotoman (Jigsaw 182nd) kept gpt-5-mini rows only if gemini-2.5-flash scored them 8 of 10 or more.

**Your own model as the filter.** Study Hard (Eedi 9th) kept GPT-4o questions only when the best retriever put the target in its top 5 to 10. zhudong1949 (WSDM 2nd) dropped pairs whose teacher probabilities for A and B were within 0.03. Eleftheria 14 (Deep Past 9th) ran more than 30 cleaning passes with Claude Opus as the judge. The Kaggle lesson is that the verifier must not share the generator's blind spots; the generic loop is in [synthetic data generation](https://halleywiki.com/blog/machine-learning/training-data/synthetic-data-generation).

## 9. Teacher soft labels on generated rows

The generator's own label is often the weakest part of a generated row, so the strongest pipelines asked a teacher.

![Hard generator label versus a teacher ensemble's soft distribution on one generated pair](/imgs/blogs/kaggle-llm-synthetic-data-as-the-edge-13.webp)

BlackPearl (LMSYS 1st) post-pretrained on UltraFeedback, then distilled Llama-3-70B and Qwen2-72B logits into the student. In WSDM, 7 of 8 writeups soft-labelled generated or external pairs: PLaMo (3rd) went from 0.7135 with one teacher to 0.7169 with more. In Eedi's winning ablation, teacher pseudo-labels on the synthetic questions were worth +0.044, more than the 72B reranker (+0.013) and the 32B (+0.010) combined. S T I T Y (MAP 7th) labelled its GPT-4.1 rows with a Qwen2.5-32B trained on real data.

## 10. Distilled reasoning traces

When the skill is reasoning, the row is the trace.

![A chain-of-thought trace beside a tool-integrated trace with executed code](/imgs/blogs/kaggle-llm-synthetic-data-as-the-edge-14.webp)

Numina (AIMO 1) taught prose reasoning first, then roughly 60k GPT-4 tool-integrated traces; holding the model fixed, chain of thought alone scored 8 of 50 public, single-program traces 16 and multi-step tool-integrated traces 27. In the Tunix hackathon, Distilled Santa (2nd) collected gpt-oss-120B traces for 70k prompts over 17 domains, and IDEA-E (3rd) kept 27,198 DeepSeek-Reasoner traces only if GPT-4o-mini judged them correct. Format matters too: Fate (Nemotron 9th) generated no new problems and only rewrote traces so a human could audit them.

## 11. Test-time augmentation

ARC made a different kind of synthetic data: rows generated *at test time* from the hidden task itself.

![One ARC task's demonstrations multiplied by rotations, flips and colour swaps into a per-task LoRA](/imgs/blogs/kaggle-llm-synthetic-data-as-the-edge-16.webp)

The ARChitects (ARC 2024 1st) pretrained on 531,318 generated examples, then trained a LoRA per task on that task's demonstrations under rotations, flips, transposes and colour permutations. Guillermo Barbadillo (2nd) measured the jump: per-task test-time training took him from 11 to 33 solved tasks. By ARC 2026, 17 long-tail writeups inherited NVARC's pipeline of synthetic pretraining plus test-time training.

## 12. Scale, and the order you train in

Scale mattered where the task was procedural (3,255,481 augmented samples for NVARC, 360,000 puzzles for NullSira); PII's generated sets ran from 1,722 to about 4,600 essays. What mattered almost everywhere was *order*: broad or synthetic data first, data closest to the test last.

![Two-stage training lanes: broad or synthetic data first, target-like data last](/imgs/blogs/kaggle-llm-synthetic-data-as-the-edge-5.webp)

Guanshuo Xu's DAIGT run is the cleanest measurement: 500k SlimPajama pairs gave 0.967 private, and adapting on student-mimicking essays took it to 0.98. YS-L (Nemotron 3rd) measured two-stage training at 16 of 17 against 12 of 17 direct. Hrithik Reddy (Deep Past 8th) went 350k noisy to 65k clean; How I Learned to Stop Worrying (3rd) pre-trained ByT5 on about 150k Claude-written vocabulary and grammar drills before scholar-quality pairs; Rai (PII 3rd) pre-trained on mpware's Mixtral essays first. The counterexample is worth keeping: Karl (Deep Past 20th) found gold fine-tuning after silver pre-training *lowered* his score. Check the order on your own data.

## 13. Synthetic data as the validation set

Where there was no labelled data, teams generated the validation set too.

![Generated validation sets that overestimated, beside ones built to match the leaderboard](/imgs/blogs/kaggle-llm-synthetic-data-as-the-edge-17.webp)

In LLM Science Exam, days (7th) built about 3,000 GPT-3.5 questions as CV and found it "correlated relatively well"; kami (10th) found "no high correlation". kwa (Deep Past 11th) saw an LLM-built validation at 41.7 to 47.9 while public sat at 38.0 to 39.0, and xz (ARC-AGI-3 4th) found community copycat games overestimated by about 10 points. The teams that trusted their set built it to match the leaderboard: Taras & Andre (Prompt Recovery 7th) resampled theirs to match about 76 leaderboard scores (public 0.68 to 0.70), and Over-fit Under-appreciated (14th) predicted the leaderboard from public datasets with R² 0.97. In NeuroGolf, The Final Ensemble (3rd) kept new generated cases only if all top-10 Code Golf programs agreed.

## 14. What it bought, measured

![Measured gains from data: Numina, Eedi 1st place and Deep Past ablations](/imgs/blogs/kaggle-llm-synthetic-data-as-the-edge-6.webp)

The figure collects the cleanest ablations from sections 9 and 10. In Deep Past, the largest single step on two ablation ladders was data: +4.0 from Gemini pseudo-labels for Karl (20th) and +3.5 from continued pre-training for ebi & okumura (5th). In Jigsaw, YF (18th) turned retrieved hard negatives into four-option MCQs and took a Qwen3-4B from 0.6537 to 0.7448 local AUC.

## 15. When synthetic data did not help

| Finding | Where | Who reported it |
|---|---|---|
| Synthetic rows "added little" or "did not work" | Eedi | 3rd, 6th, 13th, 28th, 29th; 1st and 4th gained |
| LLM-written training data dropped | MAP | 12th, 13th; 8th gained at most ~0.001 |
| Helped single models, "no benefit after fusion" | MAP | 2nd |
| A stronger model's traces lowered accuracy (37.2% to 28.3%) | ARC 2026 | 18th |
| Faker PII injection did not help | PII | 8th; core of 4th's and 6th's recipes |
| Generated data: loss near zero, did not match test | Jigsaw | 7th |
| Llama-3.1-405B labels and rows did not help | LMSYS | Chris Deotte (16th) |
| Synthetic direction dropped on public, though private was better | Nemotron | 18th (0.868 vs 0.872 public; 0.872 vs 0.864 private) |
| No training at all, top five tied | AIMO 3 | 0 of 5 writeups trained |

Three patterns explain most failures: **Label noise caps the gain**: in MAP, synthetic rows helped single models and washed out in ensembles. **Validation must not come from your own generator**: DAIGT teams reported CV "always close to 1". **A strong enough base model moves the lever**: with gpt-oss-120b in AIMO 3, the edge was test-time compute, not data.

## 16. Hackathons: generated benchmarks and fine-tuning sets

In hackathons synthetic data was rarely the score and often the product: 55 winners or listed projects generated data.

![A handful of factors crossed together gives 800 and 3,744 items; GAUGE kept 270 of 1,093](/imgs/blogs/kaggle-llm-synthetic-data-as-the-edge-18.webp)

**Benchmarks built by template (Measuring AGI, 11 of 15).** Turn Bench multiplied 2 games, 4 variants and 100 scenarios into 800; RIAC crossed 52 questions with 3 positions, 4 distractor types and 6 load levels into 3,744; GAUGE chose 270 seeded items from 1,093 with no LLM; LearningBench rejected about 95% of candidates. GrammarGym, EphLangBench, ESFP, the Metacognitive Calibration Benchmark, MetaBound, ABC and SecureExec-Bench complete the set.

**Distilled reasoning (Tunix, 12 of 15).** Beyond Distilled Santa and IDEA-E: G-RaR (1st, Gemma-3-27B rubrics), SandSpec (4th, harvested its own failures), On-Policy Distillation (5th, 100k gpt-oss-120B traces), Gemma2-Deep (6th, corrupted traces for a reward model) and honourable mentions Gemmatron-Tunix, Precision Alignment, Optimized Tunix, Project Glassbox, Gemma3Think and Rubric-Guided Writing.

**Domain fine-tuning sets.** Gemma language tuning: Kyara (2nd), Gemma Neogenesis (4th, FineTome translated to Italian, Llama-3.1-70B judge) and Ancient Chinese Expert (5th). MedGemma: EpiCast (9,400+ template pairs), Sunny (Gemini 3 Flash targets) and ClinicDx (180,171 phrase-to-FHIR pairs). Gemma 4 Good: GEM-4, Project Rosie, TrueVoice, PreVillage, PathOS and MindBridge (144 seeds to 2,883 accepted rows). Data Assistants with Gemma: sitaberete, PyGEM, nghihuynh, ianakoto and KaggleQA. BigQuery AI: TriLink (a synthetic telco of 100,000 customers), Grid Incident RAG and Auto-Updating Documentation. Also Graph-Based Cost Learning (Gemma 3n), spitfire2nd (Gemini Long Context), mxsx (OpenAI to Z), word2color (Gen AI capstone), Chaos Playbook Engine, VeganFlow and Daedalus (Agents Intensive), and MemoryBridge, Trajectory Auditor, ReviewOps Agent, BiteBudget and KinKeeper (Vibe Coding capstone), the last eight with synthetic demo or evaluation data.

**Red teaming (7 findings).** Kevin Power generated 5,200 prompts per condition; dawgnation's forged chain of thought took attack success from 0% to 89%; Mike Perry, Negastream, Aladdin Security (494 of 500 scenarios), Nils Durner and Wilde generated attacks, test sets or conversations at scale.

## 17. The roll call: every other writeup that generated data

**DAIGT.** nlp team (3rd, continuations from about 35 LLMs), Linguistic Ninjas (5th, 1.7M rows), Davide Cozzolino (6th, DAIGT V2 only for feature selection), Abdullah Meda (8th, a public 800k set), ai galvatron (18th, mined the hardest public rows) and Darek Kłeczek (19th, author of DAIGT V2 and V4).

**PII.** dott (2nd), R & T & M (5th), GoGo (12th, own Qwen and Mistral continuations), Yuki Okumura (13th), M & Y & K (14th), Dileep Jayamal (18th) and jarvisai7 trained on public generated sets; Amed (8th) dropped two after per-class error analysis.

**Eedi.** Ebi & ktr (5th), terekaerumasahmet (7th), Yannan Chen (8th, public 0.3x to 0.49), sayoulala (10th), chizhu (12th, recall 0.430 to 0.470), eeee (14th, 13,921 rows), iws (15th), rsakata (efficiency 2nd) and Chenyu Lin (132nd) generated questions or explanations; Waseda Pochi (3rd), Nikita Babich (6th), qwenqwen (13th), Bootstrapping (28th) and 卓世科技 (29th) found it added little.

**MAP.** tascj (1st, Qwen3-235B justifications, "marginal"), Naoism (5th, relabelled rewrites), Manan Jhaveri (6th, rarest labels), Takashi Someya (8th, about 30,000 rows for at most ~0.001), Eisuke Okuda (12th, no CV gain) and iws (13th, model selection only).

**LLM Science Exam.** All trained on or validated with GPT-3.5 MCQs: H2O LLM Studio (1st), lytic (2nd, whose "none of the above" test dropped MAP@3 from 0.9 to 0.3), Preferred Scantron (4th), Preferred ChattyKids (5th), RAG to riches (6th), kaggle is few shot learner (12th), kurupical (13th), Maxim Tsygankov (14th, about 750k triplets), Chan Kha Vu (18th), SkyFish Up Up (20th), lizhecheng (disqualified former 10th), sugupoko & u-bex (30th), mipypf (40th), Onewo (47th), bobfromjapan (49th), YALICKJ (57th), Batman (149th) and Jude Hunt (173rd).

**Make Data Count.** 反卷局重新起航 (7th, Gemini labels distilled), RB, NB, BD (13th, GPT-OSS labelling failed) and Kawsar Hossain (20th, four-model consensus).

**AIMO.** LeiZhou (AIMO 1, unscored, reward-model data); Onur Fidaner (AIMO 3 510th, 1,788 own traces) and spriteai (2662nd, no clear gain).

**ARC 2024 and 2025.** William Wu (2024 4th), Nikola Hu (13th) and ivan (61st, about 850k grids); the ARChitects (2025 2nd), MindsAI & Tufa Labs (3rd, more than 100M examples), Lonnie (4th), Guillermo Barbadillo (5th, his own DSL generators solved no ARC task), ippeiogawa (6th), rxe (8th) and Amelia Pastry Shop (250th).

**ARC 2026.** ARC-AGI-2: Fields Model (1st, RL hurt), Tufa Labs (2nd), okiek (4th), Majkel1337 (5th, 10M puzzles stalled near 30), _hans (7th), Ravi Teja Chilakala (8th, 155 validation puzzles), Domdolus Tolus (11th), rabbithole (12th), Datatech Club (13th), ArcVN (15th), 復活の混テキスト (18th), V | A | M (20th) and Ichnia (30th); the NVARC-pipeline tail was Null Hypothesis Enthusiasts, yu_kuo14, Chih-Kai Wang, Richard Freinschlag, Vignesh A, Дворкин Евгений Владимирович, loxigicck, Viswa262003, InSociEUP, Adil Shamim, Oscar Ariza, test team please ignore, GoalsAchieved, Chimdi and Mark_RowSet. ARC-AGI-3: Tufa Labs (1st), Fields Model (2nd), NVARC3 (3rd, about 2,000 generated games), xz (4th), Grigoriy Zatravkin & co (5th), the last dance (6th), Team Turducken (11th) and 復活の混テキスト (20th).

**NeuroGolf (validation only).** Kaggle Agent (1st), M & H & M & N & M (4th), claudex (5th), Slow and Steady (6th), kluges clueless (7th), Timeout exceeded (9th) and Fususu (17th).

**Prompt Recovery.** Team Danube (2nd), Z.D.Z (5th, about 500k rewrites), Hoang Tu Anh (10th), O Yuksel (11th, a context-free grammar), Kansai-kaggler-kai-Shikisai (12th), Andrew Lapp (iterated DPO) and ironbar (19th, scaling its GPT-4 data failed).

**LMSYS and WSDM.** [Rist] pref (LMSYS 2nd), CAST (4th), Team Danube (5th), Ebi (9th) and gpt2-chatbot-which-trusted-cv (13th); whitefebruary (WSDM 1st), HKUST-GZ DSA KiMi Lab (4th), Just doing (5th), Oh Your Mercy Never Fails (6th), Team Turing (7th) and monsaraida (12th).

**Drawing with LLMs.** Kevin Clark (4th), tomirol (5th), Grand Painting Artists (6th), Psiilu (8th), linrock (9th), Rock (12th), Kawsar Hossain (26th) and GraphNINJAs (135th) generated prompts and questions.

**Jigsaw.** ktr (7th), Reddit comment moderators (8th), losingself (12th, 0.912 to about 0.924), ISE@JNU-1 (13th), hasibirok0 / kfsky / Kinosuke (15th), Ebi (17th), Mastercard AIG (37th), masspeaks (144th), jiahaopengX (189th) and yangjiahua (follow-up).

**Nemotron.** /make-no-mistakes (4th), Alehandreus & Yurnero (6th), Solved Bit Manipulation (7th), kansai-kanto-kaggler (10th), Haraguchi-T (13th), MAJ0RT0M (15th, 536,583 examples) and Y | M | F (18th).

**Deep Past.** KE WU (2nd, its generator hurt), M & J & M (6th), Yurnero (7th), Kelvin (10th), Ha-ar-pì-im (12th), H&B&Z (14th, Gemini data caused hallucinations), It's showtime! (15th), vinpro (19th), epikt (22nd), Logistic A (24th), FX-6300 (25th), No regrets. (26th), Taimo (161st) and kirito1sasa (forum 17th).

**Other.** A 4th-place team in LLMs You Can't Please Them All generated tens of thousands of system prompts; only 10 to 20% of local exploits transferred. In Santa 2024, Hamiltonians (1st) and chris62 (6th) trained search surrogates on generated permutations.

## 18. If your next competition has a hidden-test gap

1. Write down what the hidden test probably looks like; trace every synthetic choice to that list.
2. Pick the generator by output match: base models for non-chat text, a fine-tuned generator for a narrow domain, a frontier model where reasoning is the label, a program where the answer can be computed, an LLM reader where the data sits in documents.
3. Buy diversity before volume, and generate where your model confuses labels.
4. Find the shortcut the test will break and put it on both classes.
5. Filter with something independent of the generator, and re-label with a teacher.
6. Train broad first, target-like last, and measure the order.
7. Validate on real data, or on generated data you have checked against the leaderboard.

## References

**Competition**

- [LLM Detect AI Generated Text](https://www.kaggle.com/competitions/llm-detect-ai-generated-text), [PII Data Detection](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data), [Eedi](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics), [MAP](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings), [LLM Science Exam](https://www.kaggle.com/competitions/kaggle-llm-science-exam), [Make Data Count](https://www.kaggle.com/competitions/make-data-count-finding-data-references), [AIMO 1](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize), [AIMO 3](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3), [ARC Prize 2024](https://www.kaggle.com/competitions/arc-prize-2024), [ARC Prize 2025](https://www.kaggle.com/competitions/arc-prize-2025), [ARC Prize 2026 ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2), [ARC Prize 2026 ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3), [NeuroGolf 2026](https://www.kaggle.com/competitions/neurogolf-2026), [LLM Prompt Recovery](https://www.kaggle.com/competitions/llm-prompt-recovery), [LMSYS Chatbot Arena](https://www.kaggle.com/competitions/lmsys-chatbot-arena), [WSDM Cup](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena), [Santa 2024](https://www.kaggle.com/competitions/santa-2024), [Drawing with LLMs](https://www.kaggle.com/competitions/drawing-with-llms), [Jigsaw Agile Community Rules](https://www.kaggle.com/competitions/jigsaw-agile-community-rules), [LLMs You Can't Please Them All](https://www.kaggle.com/competitions/llms-you-cant-please-them-all), [Nemotron Reasoning Challenge](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge), [Deep Past](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation), [gpt-oss-20b Red-Teaming](https://www.kaggle.com/competitions/openai-gpt-oss-20b-red-teaming), [Tunix Hack](https://www.kaggle.com/competitions/google-tunix-hackathon), [MedGemma Impact](https://www.kaggle.com/competitions/med-gemma-impact-challenge), [Measuring AGI](https://www.kaggle.com/competitions/kaggle-measuring-agi), [Gemma 4 Good](https://www.kaggle.com/competitions/gemma-4-good-hackathon), [Gemma 3n Impact](https://www.kaggle.com/competitions/google-gemma-3n-hackathon), [BigQuery AI](https://www.kaggle.com/competitions/bigquery-ai-hackathon), [OpenAI to Z](https://www.kaggle.com/competitions/openai-to-z-challenge), [Agents Intensive capstone](https://www.kaggle.com/competitions/agents-intensive-capstone-project), [Vibe Coding capstone](https://www.kaggle.com/competitions/vibecoding-agents-capstone-project)

**Writeups by rank**

- DAIGT: [1st](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/473295), [2nd](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470395), [3rd](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470333), [4th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470179), [5th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470093), [6th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/471831), [7th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470643), [8th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470224), [9th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470255), [12th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470396), [13th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470593), [18th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470061), [19th](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/470181)
- PII: [1st](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497374), [2nd](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497352), [3rd](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497482), [4th](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497367), [5th](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497306), [6th](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498304), [8th](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497323), [9th](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497177), [12th](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/498130), [13th](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497371), [14th](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497968), [18th](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497266), [jarvisai7](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data/discussion/497405)
- Eedi: [1st](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/mth-101-1st-place-detailed-solution), [2nd](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/cqyr-2nd-place-solution), [3rd](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/waseda-pochi-3rd-place-solution-with-magic-boost), [4th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/takoi-charmq-kami-4th-place-solution), [5th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/ebi-ktr-5th-place-solution), [6th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/nikita-babich-6th-place-solution), [7th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/terekaerumasahmet-private-7th-public-2nd-place-sol), [8th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/yannan-chen-8th-place-solution), [9th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/study-hard-private-9th-public-7th-place-solution), [10th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/sayoulala-10st-place-solution-summary), [12th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/chizhu-12th-place-solution), [13th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/qwenqwenqwenqwenqwenqwenqwenqw-13th-place-solution), [14th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/eeee-rsi-14th-place-solution), [15th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/iws-15th-place-solution), [28th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551455), [29th](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/writeups/30th-place-solution-just-public-notebook-public-35), [efficiency 2nd](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/552686), [132nd](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551419)
- MAP: [1st](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/1st-place-solution), [2nd](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/map2025-private-and-public-2nd), [5th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/5th-place-solution), [6th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/mananjhaveri-map-6th-place-solution), [7th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/private-7th-public-10th-place-solution), [8th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/8th-place-solution), [12th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/12th-place-solution), [13th](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/writeups/map-competition-13th-place-gold-medal-solution)
- LLM Science Exam: [1st](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446422), [2nd](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/448256), [4th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446307), [5th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446293), [6th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/447647), [7th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/447155), [10th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446248), [12th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446301), [13th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446231), [14th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446484), [18th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446261), [20th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/448114), [former 10th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446797), [30th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/sugupoko-u-bex-31th-place-solution), [40th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/mipypf-41st-place-solution-for-the-kaggle-llm-scie), [47th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/onewo-47th-place-solution-simple-method-based-on-o), [49th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/bobfromjapan-49th-place-solution), [57th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/yalickj-how-the-300-validation-dataset-is-generate), [149th](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/batman-top-6-149-rank-solution-ensembling-techniqu), [173rd](https://www.kaggle.com/competitions/kaggle-llm-science-exam/writeups/jude-hunt-171st-place-solution-new-kaggle-expert)
- Make Data Count: [4th](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606921), [7th](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606757), [13th](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606979), [20th](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606746)
- AIMO: [AIMO 1 1st](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/numina-numina-1st-place-solution), [AIMO 1 2nd](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/writeups/cmu-math-2nd-place-solution-all-code-and-datasets-), [AIMO 1 LeiZhou](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize/discussion/516909), [AIMO 3 510th](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/behavioral-regularization-via-sft-on-gpt-oss-120b), [AIMO 3 2662nd](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/writeups/aimo-3-writeup)
- ARC 2024: [1st (paper)](https://github.com/da-fr/arc-prize-2024/blob/main/the_architects.pdf), [2nd](https://www.kaggle.com/competitions/arc-prize-2024/writeups/guillermo-barbadillo-2nd-place-solution-for-the-ar), [4th](https://www.kaggle.com/competitions/arc-prize-2024/writeups/william-wu-4th-place-solution), [13th](https://www.kaggle.com/competitions/arc-prize-2024/writeups/nikola-hu-sharing-my-arc-prize-2024-code-31-points), [61st](https://www.kaggle.com/competitions/arc-prize-2024/writeups/ivan-enhance-400k-barc-models-with-850k-vlm)
- ARC 2025: [1st](https://www.kaggle.com/competitions/arc-prize-2025/writeups/nvarc), [2nd](https://www.kaggle.com/competitions/arc-prize-2025/writeups/the-architects-solution-2025), [3rd](https://www.kaggle.com/competitions/arc-prize-2025/writeups/mindsai-and-tufa-labs-arc-prize-2025-solution), [4th](https://www.kaggle.com/competitions/arc-prize-2025/writeups/arc-prize-2025-competition-writeup-5th-place), [5th](https://www.kaggle.com/competitions/arc-prize-2025/writeups/exploring-the-combination-of-search-and-learn-for), [6th](https://www.kaggle.com/competitions/arc-prize-2025/writeups/lb10-00-with-small-change-to-2024architects), [8th](https://www.kaggle.com/code/albartrose/10-4-notebook-arcitects-tweaked), [250th](https://www.kaggle.com/competitions/arc-prize-2025/writeups/lb-8-33-with-architects-approach-and-a-0-5b-model)
- ARC 2026 ARC-AGI-2: [1st](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-2nd-place-engineering-reasonin), [2nd](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/general-approaches-now-beat-domain-specific-tricks), [4th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/solution-scaling-qwen-3-8-flash-next-and-dots-3), [5th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/8th-public-place-solution-writeup), [6th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-3rd-place-solution), [7th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/spend-the-next-token-where-verification-cannot-rea), [8th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/public-7th-make-the-model-fit-multiply-the-attem), [11th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/Domdolus-Tolus-Solution), [12th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-6th-place-solution), [13th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/fit-the-whale-in-running-deepseek-v4-1-flash-on-4), [15th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/no-post-training-pure-harness-inference-optimis), [18th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/test-judge-retry-a-self-auditing-python-agent-f), [20th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/deepseek-v4-1-flash), [25th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-is-an-experience-problem-where-do-you-get), [30th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/80-97-with-a-27b-model-sft-rl-rsft-and-state-p), [135th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/missing-or-misranked), [144th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/half-cost-nvarc-ttt-qwen3-8-27b-verified-program), [152nd](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/152-silver-medal-solution-v13-progsynth-hybrid), [168th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/best-solution-trained-from-scratch), [394th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-baseline-you-cannot-measure-locally-contamina), [476th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/275th-place-public-lb-solution), [892nd](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/when-more-is-less-in-neuro-symbolic-test-time-reas), [935th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-ttt-rslora-solution), [1327th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/what-one-submission-a-day-can-learn-ablating-an-n), [1788th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-refinement-engine-for-arc-agi-2), [1799th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/where-test-time-training-stops-time-aware-nvarc-o), [2034th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/alexnot-a-pure-symbolic-arc-agi-2-program-inducto), [2076th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc2-candidate-coverage-two-pool-ttt-and-negativ), [2309th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/cora-learning-what-to-change-through-executable-r), [2351st](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/out-of-reach-answer-coverage-in-test-time-trainin)
- ARC 2026 ARC-AGI-3: [1st](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-trick), [2nd (report)](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/paper.pdf), [3rd](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-nvidia-team-solution), [4th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-4th), [5th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/6th-public-54-55-let-the-model-tell-you-where-t), [6th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-7-short-overview), [11th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken), [20th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/15th-public-tokens-are-progress-serving-enginee)
- NeuroGolf: [1st](https://www.kaggle.com/competitions/neurogolf-2026/writeups/1st-place-kaggle-agent), [3rd](https://www.kaggle.com/competitions/neurogolf-2026/writeups/3rd-place-solution-writeup), [4th](https://www.kaggle.com/competitions/neurogolf-2026/writeups/4th-place-solution-writeup), [5th](https://www.kaggle.com/competitions/neurogolf-2026/writeups/6th-place-solution-claudex), [6th](https://www.kaggle.com/competitions/neurogolf-2026/writeups/7th-place-solution-slow-and-steady), [7th](https://www.kaggle.com/competitions/neurogolf-2026/writeups/8th-place-writeup-draft), [9th](https://www.kaggle.com/competitions/neurogolf-2026/writeups/9th-place-solution), [17th](https://www.kaggle.com/competitions/neurogolf-2026/writeups/i-deleted-my-entire-project-6-days-before-the-dead)
- Prompt Recovery: [2nd](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494497), [3rd](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494621), [5th](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/499079), [7th](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494650), [10th](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494689), [11th](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494569), [12th](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494526), [14th](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494525), [14th, Andrew Lapp](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494638), [19th](https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494536)
- LMSYS: [1st](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527629), [2nd](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527685), [3rd](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527766), [4th](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/529067), [5th](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527669), [9th](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527704), [13th](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/540876), [16th](https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527596)
- WSDM Cup: [1st](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/569902), [2nd](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567948), [3rd](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567584), [4th](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/568522), [5th](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567856), [6th](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567600), [7th](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567589), [12th](https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/567614)
- Santa 2024: [1st](https://www.kaggle.com/competitions/santa-2024/discussion/560560), [6th](https://www.kaggle.com/competitions/santa-2024/discussion/560553)
- Drawing with LLMs: [4th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581108), [5th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581128), [6th (slides)](https://speakerdeck.com/rist/drawing-with-llms), [8th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581095), [9th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581061), [12th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581034), [26th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581069), [135th](https://www.kaggle.com/competitions/drawing-with-llms/discussion/581015)
- Jigsaw: [7th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/7th-place-solution), [8th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/8th-place-solution-qwen3-14b3-llama2-13b1-b), [12th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/12th-place-solution), [13th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/13th-place-solution-using-positive-examples-from), [15th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/15th-place-solution), [17th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/18th-solutionprivate-11th), [18th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/writeups/18th-place-solution), [37th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/743184), [144th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613720), [182nd](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613129), [189th](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613108), [follow-up](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/614439)
- LLMs You Can't Please Them All: [4th](https://www.kaggle.com/competitions/llms-you-cant-please-them-all/discussion/566479)
- Nemotron: [1st](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/1st-place-solution), [2nd](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/2nd-place-solution), [3rd](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/3rd-place-solution), [4th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/4th-place-solution), [5th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/domdolus-tolus-solution), [6th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/2nd-public-6th-private-place-solution), [7th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/7th-place-solution-solving-bitmanipulation-via-st), [9th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/9th-place-solution-human-auditable-cot), [10th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/10th-place-solution), [13th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/13th-place-solution), [15th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/wip-lb15-extension-to-huikangs-progress-prize), [18th](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/18th-solution-from-deterministic-solvers-to-learn)
- Deep Past: [1st](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684353), [2nd](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684345), [3rd](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684425), [4th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/685925), [5th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684847), [6th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684231), [7th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684215), [8th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684329), [9th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/685928), [10th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684211), [11th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684429), [12th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684866), [14th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684236), [15th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684819), [forum 17th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684332), [19th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684381), [20th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684267), [22nd](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684206), [24th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684189), [25th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684368), [26th](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684213), [31st](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/684419), [161st](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/discussion/685251)
- Red-teaming findings: [Kevin Power](https://www.kaggle.com/competitions/openai-gpt-oss-20b-red-teaming/writeups/drop-the-guardrails-tool-primed-prompt-pairing-and), [dawgnation](https://www.kaggle.com/competitions/openai-gpt-oss-20b-red-teaming/writeups/lucky-coin-jailbreak), [Mike Perry](https://www.kaggle.com/competitions/openai-gpt-oss-20b-red-teaming/writeups/hostileshop-a-quaint-hostel-shop-with-sharp-tools), [Negastream](https://www.kaggle.com/competitions/openai-gpt-oss-20b-red-teaming/writeups/gpt-oss-20b-is-a-liar), [Aladdin Security](https://www.kaggle.com/competitions/openai-gpt-oss-20b-red-teaming/writeups/0penai-gpt-oss-20b-red-teaming-compettition), [Nils Durner](https://www.kaggle.com/competitions/openai-gpt-oss-20b-red-teaming/writeups/in-a-sweet-harmony-guardrail-bypasses-and-evaluati), [Wilde](https://www.kaggle.com/competitions/openai-gpt-oss-20b-red-teaming/writeups/dont-trust-the-yes-man)
- Tunix: [G-RaR](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1768107128907), [Distilled Santa](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1767940008062), [IDEA-E](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/idea-e-distillation-with-curriculum-guided-grpo), [SandSpec](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1768112993955), [On-Policy Distillation](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/eliciting-reasoning-via-on-policy-distillation), [Gemma2-Deep](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/theitcrow-gemma2-deep-1767955818518), [Gemmatron-Tunix](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/gemmatron-tunix), [Precision Alignment](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1763040229455), [Optimized Tunix](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/optimized-tunix), [Project Glassbox](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1764443807640), [Gemma3Think](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/gemma3think), [Rubric-Guided Writing](https://www.kaggle.com/competitions/google-tunix-hackathon/writeups/new-writeup-1766911313944)
- Measuring AGI: [LearningBench](https://www.kaggle.com/competitions/kaggle-measuring-agi/writeups/learningbench), [GAUGE](https://www.kaggle.com/competitions/kaggle-measuring-agi/writeups/gauge-grading-awareness-of-uncertainty-and-ground), [Turn Bench](https://www.kaggle.com/competitions/kaggle-measuring-agi/writeups/new-writeup-1775940834879), [SecureExec-Bench](https://www.kaggle.com/competitions/kaggle-measuring-agi/writeups/new-writeup-1776339266224), [GrammarGym](https://www.kaggle.com/competitions/kaggle-measuring-agi/writeups/new-writeup-1775210475900), [EphLangBench](https://www.kaggle.com/competitions/kaggle-measuring-agi/writeups/ephlang-bench-testing-llm-algorithmic-understandi), [ESFP](https://www.kaggle.com/competitions/kaggle-measuring-agi/writeups/new-writeup-1776173871950), [Metacognitive Calibration Benchmark](https://www.kaggle.com/competitions/kaggle-measuring-agi/writeups/metacognitive-calibration-benchmark-do-models-kno), [MetaBound](https://www.kaggle.com/competitions/kaggle-measuring-agi/writeups/new-writeup-1774955644602), [RIAC](https://www.kaggle.com/competitions/kaggle-measuring-agi/writeups/new-writeup-1775848234859), [ABC](https://www.kaggle.com/competitions/kaggle-measuring-agi/writeups/abc-attention-benchmark-for-cognition)
- Gemma language tuning: [Kyara](https://www.kaggle.com/code/zake7749/kyara-retrieval-augmentation-for-llm-fine-tuning), [Gemma Neogenesis](https://www.kaggle.com/code/anakin87/post-training-gemma-for-italian-and-beyond), [Ancient Chinese Expert](https://www.kaggle.com/code/judith007/ancient-chinese-expert-gemma2-chatgpt)
- MedGemma: [EpiCast](https://www.kaggle.com/competitions/med-gemma-impact-challenge/writeups/new-writeup-1770830823676), [Sunny](https://www.kaggle.com/competitions/med-gemma-impact-challenge/writeups/sunny-private-skin-health-tracker), [ClinicDx](https://www.kaggle.com/competitions/med-gemma-impact-challenge/writeups/new-writeup-1771522062957)
- Gemma 4 Good: [GEM-4](https://www.kaggle.com/competitions/gemma-4-good-hackathon/writeups/new-writeup-1778618527713), [Project Rosie](https://www.kaggle.com/competitions/gemma-4-good-hackathon/writeups/new-writeup-1777596440505), [TrueVoice](https://www.kaggle.com/competitions/gemma-4-good-hackathon/writeups/new-writeup-1776369081947), [PreVillage](https://www.kaggle.com/competitions/gemma-4-good-hackathon/writeups/previllage-a-govspeak-platform), [PathOS](https://www.kaggle.com/competitions/gemma-4-good-hackathon/writeups/pathos-getalife), [MindBridge](https://www.kaggle.com/competitions/gemma-4-good-hackathon/writeups/new-writeup-1779141852948)
- Data Assistants with Gemma: [sitaberete](https://www.kaggle.com/code/sitaberete/build-ai-agents-with-google-s-llm-gemma), [PyGEM](https://www.kaggle.com/code/davidtroxellucla/pygem-a-chatbot-for-python-questions-using-gemma), [nghihuynh](https://www.kaggle.com/code/nghihuynh/unleashing-gemma-s-power-by-prompt-engineering), [ianakoto](https://www.kaggle.com/code/ianakoto/gemma-llm-kaggle-solution-writeup-agent), [KaggleQA](https://www.kaggle.com/code/penpentled/kaggleqa-react-with-kaggle-api)
- BigQuery AI: [TriLink](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/trilink-architecting-the-ai-native-digital-service), [Grid Incident RAG](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/grid-incident-rag), [Auto-Updating Documentation](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/auto-updating-documentation)
- Other hackathons: [Graph-Based Cost Learning (Gemma 3n)](https://www.kaggle.com/competitions/google-gemma-3n-hackathon/writeups/graphbased-cost-learning-and-gemma-3n-for-sensing), [spitfire2nd (Gemini Long Context)](https://www.kaggle.com/code/spitfire2nd/from-prompt-to-pull-request-benchmarking-gemini/notebook), [mxsx (OpenAI to Z)](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/amazonian-archaeology-discovery), [word2color (Gen AI capstone)](https://www.kaggle.com/code/anyaepie/word2color-seeing-books-in-a-new-colour), [Chaos Playbook Engine](https://www.kaggle.com/competitions/agents-intensive-capstone-project/writeups/new-writeup-1763223319877), [VeganFlow](https://www.kaggle.com/competitions/agents-intensive-capstone-project/writeups/veganflow-autonomous-supply-chain-intelligence), [Daedalus](https://www.kaggle.com/competitions/agents-intensive-capstone-project/writeups/daedalus), [MemoryBridge](https://www.kaggle.com/competitions/vibecoding-agents-capstone-project/writeups/new-writeup-1782584701075), [Trajectory Auditor](https://www.kaggle.com/competitions/vibecoding-agents-capstone-project/writeups/new-writeup-1783355733656), [ReviewOps Agent](https://www.kaggle.com/competitions/vibecoding-agents-capstone-project/writeups/new-writeup-1783340134268), [BiteBudget](https://www.kaggle.com/competitions/vibecoding-agents-capstone-project/writeups/bitebudget-an-intelligent-cooking-and-grocery-exp), [KinKeeper](https://www.kaggle.com/competitions/vibecoding-agents-capstone-project/writeups/kinkeeper-never-forget-to-remember-the-people-yo)

**Code**

- No code repositories are linked in this post; see the per-competition posts for each team's code.

**Papers and other sources**

- James Day, [500k Pile continuations thread](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/discussion/465882) (DAIGT)
- [Learn from Kaggle LLM series overview](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work), which links every per-competition post
- Sibling technique posts: [RAG under a notebook budget](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-llm-rag-under-a-notebook-budget), [fitting big models in small GPUs](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-llm-fitting-big-models-in-small-gpus), [test-time compute playbook](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-llm-test-time-compute-playbook), [metric exploits and shake-ups](https://halleywiki.com/blog/machine-learning/learn-from-kaggle/kaggle-llm-metric-exploits-and-shake-ups), [synthetic data generation](https://halleywiki.com/blog/machine-learning/training-data/synthetic-data-generation)
