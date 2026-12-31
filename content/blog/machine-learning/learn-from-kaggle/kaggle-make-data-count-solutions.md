---
title: "Make Data Count: how the top 20 teams found dataset citations, and why the LLM was the smallest lever"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "A synthesis of the top 20 finishers in Kaggle's Make Data Count competition: why looking candidates up in the sources the labels were built from beat every extractor, why CatBoost on metadata typed DOIs better than an LLM, and where the LLMs actually earned their points."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "information-extraction", "scientific-literature", "data-citation", "catboost", "qwen", "label-noise", "leaderboard-shake-up"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 65
---

> **TL;DR.** In Make Data Count, Finding Data References (2025), 1,282 teams had to list every research dataset a scientific paper cites and tag it Primary (made for this paper) or Secondary (reused). Ali and Kea won with a private F1 of 0.79732. Their candidates came from the very corpora the hidden labels were built from, their DOI typing was a CatBoost model on registry metadata, and their LLM, a 0-shot Qwen2.5-Coder-32B, only typed accession IDs. The decisive lever was **retrieval from the label source**: 14 of the 15 top-20 writeups looked their DOIs up there, and the one that did not finished 20th. The one lesson: before you choose a model, find out how the labels were made.

![The lever strip with Retrieval lit: Make Data Count was decided by looking IDs up in the citation corpus and Europe PMC mined terms the labels came from, with a weaker metric lever for dropping rows you cannot type](/imgs/blogs/kaggle-make-data-count-solutions-1.webp)

The strip above frames every post in this series, with the decisive lever lit. This competition belongs in a series about LLM competitions with an asterisk. It looked like an LLM task: read a messy PDF, find the dataset mentions, judge from the prose whether the authors made the data or borrowed it. And 12 of the 15 top-20 teams with writeups did put an LLM in their type decision. But when you ask where the private points came from, the answer is uncomfortable for anyone who came to fine-tune: most of the score came from a lookup table and a page of rules, the models added the last few hundredths, and the best DOI model in the competition was not a language model.

This post covers every published writeup: 23 on the competition's writeups tab, all covered. Fifteen come from the top 20 private finishers, five top-20 teams posted nothing and are named as such, and the top 10 each get their own analysis and figure. New to the series? Start with [how Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work).

## 1. The task in 60 seconds

Make Data Count is a DataCite initiative that wants datasets cited, and counted, the way papers are. The competition ran from 2025-06-11 to 2025-09-09 with $100,000 in prizes ($40k, $20k, $17k, $13k and $10k for places 1 to 5), and drew 1,282 teams and 36,850 submissions.

![Notebook budget card and an illustrative paper fragment: a GEO accession introduced with a deposit phrase becomes a Primary row, a reused atlas accession becomes a Secondary row, and a gene nomenclature ID produces no row](/imgs/blogs/kaggle-make-data-count-solutions-2.webp)

Input: a paper from the Europe PMC open-access subset, as a PDF and, for most articles, XML. Output: one row per referenced dataset, `(article_id, dataset_id, type)`. A dataset is identified by a **DOI**, such as `https://doi.org/10.5061/dryad.6m3n9` for a Dryad deposit, or an **accession ID** from a biological database: `GSE12345` in GEO, a PDB code like `1Y2T`, `E-MEXP-568` in ArrayExpress, a BioSample `SAMN...`. The type is **Primary** if the data was generated for this paper and **Secondary** if it is reused. Articles citing no dataset must be left out.

Training had 524 PDFs; the hidden test about 2,600 articles. It was a code competition: CPU or GPU notebook, at most 9 hours, internet off, public leaderboard on 30% of the test and the private 70% paying out.

The figure's right half holds the whole difficulty. One paper mentions three identifiers. Two are datasets, one deposited by the authors and one compared against. The third looks exactly like an accession to a regex but is a gene nomenclature ID the labels never contain. A solution must know, for every string, whether it counts at all, and then whose data it is.

## 2. The metric, worked on a toy

The score is a global F1 over unique `(article_id, dataset_id, type)` tuples, pooled across the test set:

$$
F_1 = \frac{2\,TP}{2\,TP + FP + FN}
$$

A tuple is a true positive only if all three fields match. As the 3rd-place team spelled out, finding the right dataset with the wrong type costs you **twice**: a false positive for the tuple you submitted and a false negative for the one you missed.

![Global F1 on a toy with four gold tuples: perfect scores 1.000, dropping the one uncertain row scores 0.857, guessing its type wrong scores 0.750, and extracting everything including three non-dataset IDs scores 0.727](/imgs/blogs/kaggle-make-data-count-solutions-3.webp)

Take four gold tuples. All four right: 1.000. Leave the uncertain one out: 3 TP, 0 FP, 1 FN, so $\frac{6}{7} = 0.857$. Submit it with the wrong type: 3 TP, 1 FP, 1 FN, so $\frac{6}{8} = 0.750$. When you cannot type a dataset, omitting it beats guessing. Now a greedy extractor that finds all four datasets but also submits three identifiers the labels do not contain: 4 TP, 3 FP, $\frac{8}{11} = 0.727$, worse than missing a dataset outright. Precision on *which* IDs count matters as much as recall, and the type decision is worth double.

Mid-competition the host found partially labelled training articles, listed their unlabelled citations as "Missing", changed the metric to ignore unlabelled citations in such articles, and rescored every submission.

## 3. What made it hard: the labels came from a machine

The hard constraint was not the PDFs or the 9 hours. It was the labels. Per the host, quoted in the 1st-place writeup, accession IDs came from **Europe PMC's text-mined terms** (a named-entity tagger run over the open-access corpus) and DOIs from **DataCite's Data Citation Corpus**, a database of dataset-to-article links. Human labellers then judged Primary versus Secondary from the PDF.

Roderic Page hand-annotated the training PDFs and published the result: the official labels scored an F1 of **0.446** against his annotations. A careful human reader agreed with the answer key less than half the time, and the host acknowledged label issues in a data-quality mega-thread.

That reframed the task from "which datasets does this paper cite?" to "which datasets would *this pipeline* have recorded?" A perfect reader would be punished for every dataset the text miner missed. Khoi Nguyen said it early: the leaderboard favoured *fewer* references, so the task was "retrieval vs agreeing with labels". The winners took that literally and downloaded the label generator.

## 4. Top-20 scorecard

Private F1 from the leaderboard; "Public" is the public rank. Gold ended at rank 12 (13th place wrote that they missed gold "by one rank").

| Rank | Team | Private F1 | Public | Key idea | Source |
|---|---|---|---|---|---|
| 1 | Ali / Kea | 0.79732 | 9 | Corpus v4.1 + Europe PMC lookup; CatBoost on metadata for DOIs; 0-shot Qwen2.5-Coder-32B for accessions | [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606853) |
| 2 | Mohsin and Nikhil | 0.78648 | 10 | 100% candidate recall; rules alone gold; MedGemma-4B LoRA + BiomedBERT | [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606786) |
| 3 | BRBR | 0.77292 | 12 | Dump lookup; rules, then 6-fold DeBERTa-v3-large with EMA | [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606879) |
| 4 | [NVIDIA] Raja & Ahmet & David | 0.76788 | 1 | Agent-made synthetic labels; 14B to 32B to 72B Qwen2.5 cascade | [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606921) |
| 5 | cm391 | 0.76167 | 7 | Lookup + family filter; XML context and registry metadata into two 32B Qwens | [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606769) |
| 6 | Team | 0.75866 | 2 | Lookup + ordered hand rules; no LLM (an off-the-shelf NER model reads authors) | [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606867) |
| 7 | 反卷局重新起航 | 0.75232 | 5 | Gemini labels distilled into 7B and 14B classifiers, 3-model vote | [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606757) |
| 8 | zhang2dog | 0.74574 | 13 | Fine-tuned Qwen2.5-32B for DOIs; table-aware prompts for accessions | [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606768) |
| 9 | flash attention | 0.74556 | 14 | Deposit rule gated by embeddings; 0-shot Qwen2.5 DOI chain | [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606743) |
| 10 | Khoi Nguyen | 0.74105 | 19 | Lookup, LB-probed prefixes, all SAMN Primary; no model | [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606740) |
| 11 | Have Hope | 0.73952 | 3 | Prefix filter with LLM re-extraction; keyword-gated LLM (overfit) | [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606940) |
| 12 | choya & Okumura & takai | 0.73197 | 6 | 0-shot Qwen2.5-72B-AWQ with corpus-graph features; BioSample date rule | [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606745) |
| 13 | RB, NB, BD | 0.73164 | 15 | GROBID XML for DOIs, provided XML for accessions, Qwen2.5-32B | [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606979) |
| 14 | Takashi Someya | 0.73066 | 11 | unknown | no writeup |
| 15 | idk | 0.72799 | 4 | Registry metadata for all families; LLM author-ownership decision | [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606751) |
| 16 | Viktoria | 0.69469 | 26 | unknown | no writeup |
| 17 | wolf | 0.68027 | 23 | unknown | no writeup |
| 18 | hamlet | 0.66881 | 18 | unknown | no writeup |
| 19 | Ebi | 0.66631 | 8 | unknown | no writeup |
| 20 | Kawsar Hossain | 0.65779 | 20 | Regex only, no lookup; DeBERTa filters, QLoRA Qwen2.5-3B, Light-R1-14B | [writeup](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606746) |

The spread from 1st to 13th is 0.066 F1, smaller than any top team's public-to-private drop: the winners lost 0.094, the public leaders 0.150.

## 5. The top-20 landscape

![Technique matrix for the top 20: 14 of 15 writeups looked DOIs up in the citation corpus, 13 looked accessions up in Europe PMC mined terms, 12 used author or metadata overlap, 12 used an LLM in the type decision, only 5 fine-tuned one, and five columns are question marks for teams with no writeup](/imgs/blogs/kaggle-make-data-count-solutions-5.webp)

Read the matrix top down and it tells the story in order of importance. Each row below gets what it is, why it paid here, and how much weight I put on it.

**Table stakes: lookup in the label source.** Fourteen of 15 writeups took DOI candidates from the Data Citation Corpus or the DataCite dump; 13 took accession candidates from Europe PMC's mined terms (11th did not say; 20th did not). All kept a candidate only if the ID literally appeared in the text. *Why it paid:* the answer key was generated from these two sources, so a lookup reproduces both the key's hits and its misses; 1st place's DOI lookup reached 0.935 mention F1 on train, 2nd place's 0.964 and 0.98. *Assessment:* this is most of the score (the ladder in section 6 puts the step from model extraction to lookup at 0.087 private), it costs a download and a join, and it is entirely specific to this host. On new papers not yet in any corpus it is worth nothing, which is STORM's fairness point in section 9.

**Family filters.** Thirteen writeups dropped families the labels never contain: `GCA_` assemblies, `HGNC:` gene names, `GO:` terms, `RRID:` IDs, figshare and HEPData DOIs. Three said they probed the leaderboard to choose families (1st, 6th, 10th). *Why it paid:* the host filtered the miner's output before labelling, and every unfiltered family is pure false positives; 10th place's single prefix was worth 0.08. *Assessment:* the coarse filters (gene names, ontology terms) are principled and transfer to any data-citation tool; the fine ones tuned on the public split are where the shake-up landed, including the winner's 0.090 accession-lane fall.

**The type decision: default plus a few rules.** Nine of 15 typed most accessions by rule: default Secondary, a BioSample (`SAMN`) rule for Primary (2nd place's final accession typing is not stated, so it counts as unknown). *Why it paid:* most accession families in the labels are overwhelmingly reused, and new BioSamples are almost always the paper's own deposit; Hzwlf's all-SAMN-Primary rule beat his LLM classifier 0.660 to 0.600. *Assessment:* a rule here is not laziness; with labels this noisy it is the variance-minimising choice, and only 1st, 5th and 8th place beat it with a model, each by giving the model richer context.

**Ownership for DOIs.** Twelve of 15 typed DOIs with author or metadata overlap. *Why it paid:* a DOI is a registry record with named creators, and "did the paper's authors make this?" is the definition of Primary. *Assessment:* the single most transferable signal in the competition and the cheapest; it gave the winners their 0.87 type F1 with a tree, and 7th place's unselected extension of it to GISAID was worth +0.019.

**The models.** Twelve of 15 used an LLM somewhere in the type decision; three of the top 10 used none (3rd used DeBERTa, 6th rules plus an NER model for author names, 10th only rules). Only 5 fine-tuned an LLM (2nd, 4th, 7th, 8th, 20th) and 6 prompted one zero-shot (1st, 5th, 8th, 9th, 12th, 20th). Three trained on synthetic or teacher-LLM labels (4th, 7th, 20th). Named LLMs were nearly always Qwen2.5, usually 32B with AWQ under vLLM, the size that fits Kaggle's two T4s. *Assessment:* models bought the last 0.03 to 0.05 (2nd place measured 0.047), which is the whole gap between 13th and 1st, so they mattered for the prize and little for the medal. Fine-tuning versus prompting made no consistent difference; what the model was shown made a large one.

**What separated the top 5.** All five spent model capacity on the hard calls (DOIs and SAMN) *and* fed the model real metadata: Crossref and DataCite fields for CatBoost, DataCite abstracts for MedGemma, titles for DeBERTa, registry metadata in Qwen prompts. Ranks 6 and 10 stopped at rules and still took gold. Ranks 11 to 15 layered LLMs over hand rules that fit the public 30%. *Assessment:* "metadata into the model" is the pattern to copy; "LLM over hand rules picked on public" is the pattern that fell.

**Contradictory findings.** Each is a case where the same technique helped one team and hurt another, and the reason is usually that it encodes a property of the split rather than of the task.

- *Drop accessions in articles with DOIs.* Helped 1st and 2nd; 4th used a conditional version (data-availability DOIs, or Primary DOI probability over 0.8); 3rd reports dropping the DOIs instead and also gaining (its public code switches on counts); 13th's unselected mutual-exclusivity submission would have been gold. 9th says it lowered his score. *Assessment:* the training labels almost never hold both kinds in one article, so the switch is real for this key, but which side to drop depends on your type accuracy per side. Pure competition artefact.
- *Fine-tune or prompt.* Fine-tuning helped 8th, and synthetic warm-up gave 4th about +0.02; 13th says fine-tuning did not work, and 9th found GPT-5, Claude 4 and Grok 3 no better than zero-shot Qwen2.5-32B, so skipped it. *Assessment:* with 524 noisy PDFs, gradient updates mostly fit noise; fine-tuning paid only where someone made more labels first (4th, 7th).
- *Bigger models.* 12th ran Qwen2.5-72B and 4th sent its hardest cases to 72B; 13th and 9th found 72B no better, and NeoNa (27th) found 14B "much better than 32B for IDs". *Assessment:* size was not the constraint; context and label noise were. The cascade is the only form in which 72B clearly earned its time.
- *LLMs for accession type.* 1st and 8th used one; 12th lists it as a failure and 9th chose a rule because the labels were too noisy to learn. *Assessment:* it works only with a smoothing rule (1st's family majority) or table context (8th); a bare snippet prompt does not beat the default-Secondary rule.

## 6. Where the points came from

This is what the matrix cannot show. Several writeups reported scores for intermediate pipelines, so we can build a ladder of private F1 from "no lookup, all model" to "lookup plus the best models".

![Private F1 ladder from the writeups: pure ML extraction without the corpus 0.613, the same with a corpus filter 0.647, a CPU lookup with rules and no model 0.70, 2nd place's lookup plus heuristics with no model 0.739, 2nd place's final with MedGemma and BiomedBERT 0.786, and 1st place's final 0.797](/imgs/blogs/kaggle-make-data-count-solutions-4.webp)

1. STORM, 22nd on the private board, ran "pure ML" without the corpus: regex highlights, Qwen 7B and 14B extraction from an 80-character window, a fine-tuned Qwen 14B filter and a four-prompt type classifier. Private **0.613**; adding the corpus as a filter gave **0.647**.
2. The 5th-place author published a CPU-only notebook: lookup, family filter, rules, no model. Private **0.70**.
3. 2nd place's lookup plus five rules, no model: private **0.739**, gold on its own. Their words: "No model required to get a gold medal!"
4. 2nd place's final, with MedGemma-4B and BiomedBERT on top: **0.786**.
5. 1st place's final: **0.797**.

The models are worth about 0.047 at the top (0.786 minus 0.739, same team, same candidates). The step from a model-heavy extractor to a model-free lookup (0.613 to 0.70) is nearly twice that. 1st place's own split sharpens it: DOI-only scored 0.350 private, accession-only 0.664, and accessions, whose candidates came straight from Europe PMC, were most of the test (they estimated about 70% of rows).

None of this makes LLMs useless. The last 0.05 separates 1st from 13th, and that is where the prize money was. It says the LLM was the last lever, pulled after the two bigger ones.

## 7. The winning solution, explained

![First place pipeline: cleaned PDF text feeds two lanes; DOIs come from Citation Corpus v4.1 and are typed by 6-fold CatBoost on Crossref and DataCite metadata, accessions come from the corpus plus Europe PMC mined terms and are typed by a 0-shot Qwen2.5-Coder-32B with A/B logits](/imgs/blogs/kaggle-make-data-count-solutions-6.webp)

### The intuition: retrieve from the label generator, type with the right tool

Kea Kohv and Ali Salhi started from the host's description of where labels came from: if the answer key was made by a citation corpus and a text miner, the best candidate generator *is* that corpus and that miner. No extractor agrees with an NER system's misses better than the NER system. Then they split the problem, because a DOI's type is about *who made the dataset*, a metadata question, while an accession's type is about *how the paper talks about it*, a language question. Each half got a different model.

### The pipeline, end to end

The solution has two steps per identifier kind: decide which IDs to emit for an article, then type each one. PDFs became plain text through PyMuPDF, like most of the field, and the text was cleaned of stray whitespace and Unicode-normalised before any matching, because a DOI broken across a PDF line is invisible to an exact string search. The DOI lane runs first. The accession lane runs second and only on articles where the DOI lane emitted nothing. The whole thing took **29 minutes on the 524 training PDFs** (13 for the DOI lane, 16 for accessions), CatBoost training included; the writeup reports no test-time figure, so the honest statement is that it fit the 9-hour notebook with a lot of room, and the team says they never bothered optimising it.

### The mechanism: DOIs

DOI candidates were Data Citation Corpus v4.1 pairs whose source is DataCite. They picked v4.1 over v3 because it scored slightly better against the training labels. A candidate survived only if the DOI appeared in the article's PDF or XML text.

![The 1st place DOI lane on train drawn to scale: of 325 gold DOIs, 302 found and 23 missed, plus 19 extra predictions; F1 bars for detection 0.935, type 0.87 on the true positives and end to end 0.82](/imgs/blogs/kaggle-make-data-count-solutions-19.webp)

On train that rule produced 321 predictions against 325 gold, non-missing dataset DOIs: 302 true positives, 19 false positives, 23 misses. Precision is 302/321 = 0.941, recall 302/325 = 0.929, mention-level F1 **0.935**. The misses are pairs the corpus never recorded; the false positives are mostly version mismatches (`.v1` against `.v2`) or label errors. The DataCite dump would have lifted recall to 100%, and they tried it, but it added more false positives than true ones in cross-validation, so they stayed with the corpus. That is the first quiet decision in this solution: they optimised F1 against the label generator, not recall against the truth.

For type they leaned on registry metadata, not prose. Article metadata came from Crossref (authors, title, year, publisher, journal), dataset metadata from DataCite (authors, year). Features compared article and dataset titles, author lists and years, with publisher, journal and repository as categoricals and the number of DOI predictions per article as a count. The model was a **6-fold CatBoost**, stratified by type and grouped by article, because the test held unseen articles and a random split would leak an article's other DOIs into validation. The writeup names title and author similarity as the top features; the published notebook shows authors far ahead of titles (below). Out-of-fold type F1 on the 302 true positives was **0.87**; folding in the detection errors, the end-to-end DOI triple F1 was **0.82**.

Why metadata beat language here: a DOI is a deposit with a registry record. Whether the paper's authors made it is written in the record (the dataset's creators) and in the paper's byline, and comparing two author lists is a tabular job a gradient-boosted tree does well on 300 rows. The sentence around the DOI is often a bare "data are available at doi:..." that reads the same for an owner and a re-user. Qwen for DOI type, even with the same metadata plus a snippet, lost to CatBoost; Qwen as a reviewer of CatBoost's predictions did not help; DataCite relation types such as `IsSupplementTo` and article-context features added nothing they could measure (Kea later wrote in the comments that the relations made the score worse). (For gradient boosting's failure modes on small tabular data, see [debugging gradient boosting and class imbalance](/blog/machine-learning/debugging-training/gradient-boosting-and-imbalance-debugging).)

### The mechanism: accessions

The team did not extract accessions at all. Candidates came from two sources joined on article ID: corpus v4.1 rows with source `eupmc`, and the raw Europe PMC text-mined-terms files the corpus is built from. They needed both because the corpus is a filtered subset: Cellosaurus is missing from the corpus but present in the test labels, while the corpus's Protein Data Bank rows are far fewer than Europe PMC's and agree *better* with the labels. So each family was taken from whichever source matched the labels, chosen on train and on leaderboard submissions. The final whitelist has 31 corpus families (ArrayExpress, InterPro, ChEMBL, UniProt, PDB, BioSample, GEO and others) and 27 Europe PMC families; on the corpus side it leaves out genome assemblies, EGA, AlphaFold, HGNC, dbSNP and DOI-style repositories such as Dryad and PANGAEA. The European Nucleotide Archive hurt unfiltered and helped once restricted to prefixes such as `SR`, `ERR`, `CP`, `KX` and `K` plus five digits. They kept the casing Europe PMC mined, and kept an ID only if it occurred in the article.

![Illustrative article in the 1st place accession lane: an HGNC term is dropped by the family whitelist, Qwen2.5-Coder-32B votes A or B per GEO and BioSample mention, and the family-majority rule flips the one GEO B to Primary](/imgs/blogs/kaggle-make-data-count-solutions-21.webp)

Type went to **Qwen2.5-Coder-32B**, AWQ-quantised and served with vLLM, prompted zero-shot with a very simple prompt and the context snippet around the ID. The Coder variant classified better than the base model. A `MultipleChoiceLogitsProcessor` forced the output to A or B, [constrained decoding](/blog/machine-learning/inference-engineering/constrained-decoding-from-first-principles-masking-logits-with-an-fsm) in its simplest form, so there was nothing to parse. For BioSample IDs the prompt also carried the article title, authors and year from Europe PMC plus the BioSample submitter name and date from the NCBI API. The aim was insurance: other teams forced every SAMN to Primary, and the winners wanted a model that could still say Secondary if the private split held reused BioSamples. It tied on public and cost 0.001 on private; the insurance was not needed. A final rule set each corpus family's type to its majority within the article, since a paper that deposits one GEO series usually deposits its siblings. AWQ is what fit 32B into the notebook; see [weight-only quantization with GPTQ and AWQ](/blog/machine-learning/edge-ai/llm-quantization-weight-only-gptq-awq).

The last structural choice was **no accessions for articles with a predicted DOI**. Public advice said the opposite, and 9th found it lowered his score, but it raised the winners' leaderboard. It fits the label process: an article seems to have been labelled from one source or the other, rarely both.

### Validation, ablation and what each lane is worth

Some training articles were sparsely labelled: once a labeller marked one ID "Missing", the article got no other labels, so every correct prediction there counted as a false positive. Following mccocoful, the team dropped those articles from local F1. The adjusted score tracked the leaderboard better, for DOIs more than accessions, but never reliably, so leaderboard submissions decided which accession families the public test contained.

![Grouped bars for 1st place by lane: DOI-only scores 0.573 adjusted train, 0.362 public, 0.350 private; accession-only 0.611, 0.754, 0.664; full solution 0.889, 0.890, 0.797; runtimes 13, 16 and 29 minutes](/imgs/blogs/kaggle-make-data-count-solutions-20.webp)

| Lane | Runtime (train) | Train F1, adjusted | Public | Private |
|---|---|---|---|---|
| DOI only | 13 min | 0.573 | 0.362 | 0.350 |
| Accession only | 16 min | 0.611 | 0.754 | 0.664 |
| Full solution | 29 min | 0.889 | 0.890 | 0.797 |

Three readings. First, accessions carry the leaderboard: by the team's estimate about 70% of the scored rows, and the accession lane alone reaches 0.664 private against 0.350 for DOIs. Second, the DOI lane generalised and the accession lane did not: DOI-only lost 0.012 from public to private, accession-only lost 0.090. The family whitelist was partly tuned on public submissions, and that is where the shake-up hit even the winner. Third, the full solution's public-to-private drop (0.093) is almost exactly the accession lane's, which says the winners did not out-generalise the field; they fell as far as everyone else from a higher starting point, because both of their lanes started from the label source.

### Why it beat 2nd place

The gap was 0.011 (0.79732 against 0.78648), and no shared ablation isolates it, so this is inference from the two writeups. Both teams used the label sources for candidates. The differences sit in typing. For DOIs, 2nd place fed MedGemma-4B a 2,048-token text context built around the dataset's abstract; 1st place did not read the text and compared metadata, the signal 2nd place's model had to infer from prose. For accessions, 2nd place relied on rules (SAMN and EMDB Primary), with a BiomedBERT accession model whose role in the final blend is not stated; 1st place asked a 32B model about every mention and smoothed it with the family majority. 1st place also used a newer corpus (v4.1 against v2). If one choice deserves the credit, it is the DOI typer: 2nd place's own ladder shows that most of their model gain came from the DOI model (0.739 to 0.784), the stage where the winners had a structurally better input.

### What the winners tried that failed

- **Qwen for DOI type** with metadata and snippet, and Qwen as a reviewer of CatBoost: both worse. The model was being asked to rediscover an author-overlap feature the tree already had exactly.
- **DataCite relation types** (`IsSupplementTo` and similar) as DOI features: the writeup reports no gain and says they may not have pushed it; Kea's forum comment says rule and feature versions both worsened the score. 2nd place made the same relation a Primary rule and kept it, so the signal is real but already covered by author overlap.
- **Article-context features for DOIs:** no gain, the same lesson as the Qwen result.
- **A fancier accession prompt**, article metadata in it, or the prompt written in Chinese: none helped. With noisy labels, prompt variance was below the leaderboard's noise floor.
- **Marker for PDF parsing:** better text, too slow for the notebook.
- **Metadata for PDB and BioProject prompts:** started, ran out of submissions. They name it as the obvious next step.

### What the published notebook adds

Ali and Kea published the whole [141-cell notebook](https://www.kaggle.com/code/keakohv/mdc-1st-place-solution-catboost-and-qwen), and Kea later added a [type confusion-matrix notebook](https://www.kaggle.com/code/keakohv/type-confusion-matrices-for-mdc-1st-place-soluton), a [repo that rebuilds the Europe PMC article metadata](https://github.com/KeaKohv/make-data-count-competition-additional-code) and public copies of their inputs (the [filtered corpus](https://www.kaggle.com/datasets/keakohv/data-citation-corpus-v4-1-eupmc-and-datacite), the [accession-to-article map](https://www.kaggle.com/datasets/keakohv/eupmc-accession-ids-to-article-mapping), [DataCite creators](https://www.kaggle.com/datasets/keakohv/datacite-datasets-creators-and-published-year), [BioSample submitters](https://www.kaggle.com/datasets/keakohv/biosample-accession-id-submitter-and-date)). Reading the code changes three details of the story above.

![1st place CatBoost DOI typer: mean feature importance over six folds is led by author overlap fraction and author Jaccard, and a single any-overlap rule gets 267 of 302 rows right against the model's 265](/imgs/blogs/kaggle-make-data-count-solutions-22.webp)

**The typer is mostly one feature.** Mean importance over the six folds, from the notebook's `feature_importances.csv`:

| Feature | Importance | Feature | Importance |
| --- | --- | --- | --- |
| author overlap fraction | 23.88 | year difference | 4.51 |
| author Jaccard | 12.23 | dataset creator surname found in article text | 4.08 |
| dataset publisher | 8.99 | first author match | 3.02 |
| article publisher | 7.70 | title character cosine | 2.94 |
| dataset count in article | 5.37 | title token Jaccard | 2.87 |
| repository | 4.87 | title similarity | 1.99 |

The two author features sum to 36.1 and the three title features to 7.8. I also scored the saved out-of-fold predictions (302 rows) against a one-line rule, "`author_jaccard > 0` means Primary, otherwise Secondary". This is my recomputation, not something the authors report.

| Typer | Correct of 302 | Accuracy | Primary F1 | Secondary F1 | Macro F1 |
| --- | --- | --- | --- | --- | --- |
| 6-fold CatBoost, out of fold | 265 | 0.878 | 0.904 | 0.831 | 0.867 |
| any author overlap | 267 | 0.884 | 0.906 | 0.848 | 0.877 |

A two-row difference is noise, and it says nothing about the hidden test. It does say where the gain is: the win is the decision to fetch both author lists, and the tree around that signal is close to optional. The fold accuracies in the run log (0.93, 0.96, 0.65, 0.89, 0.93, 0.84) show how unstable 302 grouped rows are.

**The model does glance at the text.** One feature asks whether any dataset creator's surname appears in the snippets around the DOI:

```python
        # Combine all contexts
        article_text = ' '.join(contexts)

        # Extract creator last names
        creator_names = normalize_authors(row[ds_auth_col])

        # Check if any creator last name appears in article text
        for name in creator_names:
            if len(name) > 2 and name in article_text:  # Only check names longer than 2 chars
                return True
```

From cell 76 of the [notebook](https://www.kaggle.com/code/keakohv/mdc-1st-place-solution-catboost-and-qwen) (Kaggle's default public-notebook licence is Apache 2.0; I could not verify it per notebook). It is a substring test, so a three-letter surname can match inside an ordinary word. It catches the self-citation case that the byline comparison misses when the registry record lists one depositor.

**The family majority does not group families for every row.** Cell 133:

```python
# So we'll do type postprocessing only on the corpus repositories, all eupmc will be "non-corpus"
acc_sub_df['repository'] = acc_sub_df['corpus_repository'].fillna(
    "non-corpus"
)

# Group by article_id and repository and make the type within that to be the most frequent
# For each (article_id, repository) combination, find the most frequent type
most_frequent_types = (
    acc_sub_df.groupby(['article_id', 'repository'])['type']
    .agg(lambda x: x.mode()[0])  # mode()[0] gets the most frequent
```

Line by line: rows that came only from the raw Europe PMC mapping have no corpus repository, so `fillna` puts them all in one bucket per article; `groupby` then votes inside (article, bucket); `mode()[0]` takes the alphabetically first mode, so a tie resolves to Primary. In the train run 262 of 734 accession rows sat in that shared bucket, and 2 of the 45 articles with such rows mixed families in it (Cellosaurus with BioModels and ChEMBL, for instance). A comment in the cell says that extending the vote to real Europe PMC families lowered the leaderboard a little.

**Settings, as run.** CatBoost: multiclass, 1,000 iterations with early stopping at 20 rounds, learning rate 0.03, depth 6, balanced class weights, test prediction averaged over the six folds. Qwen: `qwen2.5-coder` 32B AWQ under vLLM's older V0 engine (the newer one lacked logits processors), two GPUs in tensor parallel, maximum length 5,120, temperature 0.1, one output token, seed 777. The accession context is the first match only, about 400 characters each side and at most 900 in total, and the system prompt is just the two definitions (A, generated for this study; B, reused) followed by "Respond with only one letter".

**Two numbers that need care.** The run log ends near 31 minutes. And the "accession only 0.611" train score in the table above counts every DOI in the gold as a miss. Restricting to accession articles and dropping the sparse labels, the same run scores 343 true positives, 61 false positives and 51 misses on triples, F1 **0.860**. On dense articles the full pipeline's mention F1 is 0.943 and its typed F1 0.886, so typing costs 0.057 there. The notebook intro also notes that removing a duplicated CatBoost feature moved private from 0.79702 to 0.79790; the leaderboard's final figure is 0.79732, and these differences are too small to interpret.

### A toy version

The core idea in about 40 lines, an illustrative toy, not any team's code: a greedy extractor against a lookup in the label source, with the same naive type rule.

```python
# Illustrative toy, not any team's code: why "look it up in the label source" beats "extract everything".
import re

papers = {
    "A1": "Reads were deposited at GEO under GSE20001; we compared them with GSE11111. "
          "Gene names follow HGNC:1100 and terms GO:0008150.",
    "A2": "Our data are available from Dryad (doi:10.5061/dryad.x1y2) and we reused "
          "structure PDB 1Y2T. See also 10.1038/nature1234 for methods.",
}
# What the hidden labels were built from: a citation corpus (DOIs) and text-mined terms (accessions).
label_source = {
    "A1": {"GSE20001", "GSE11111"},
    "A2": {"10.5061/dryad.x1y2", "1Y2T"},
}
gold = {("A1", "GSE20001", "Primary"), ("A1", "GSE11111", "Secondary"),
        ("A2", "10.5061/dryad.x1y2", "Primary"), ("A2", "1Y2T", "Secondary")}

ID = re.compile(r"10\.\d{4,9}/[\w.]+\w|GSE\d+|HGNC:\d+|GO:\d+|PDB (\w{4})")

def extract_all(text):                      # a greedy extractor
    return {m.group(1) or m.group(0) for m in ID.finditer(text)}

def lookup(aid, text):                      # keep only label-source IDs that occur in the text
    return {d for d in label_source[aid] if d in text}

def type_rule(aid, d, text):                # toy ownership rule: deposit phrase or Dryad => Primary
    near = text[max(0, text.find(d) - 40): text.find(d)]
    return "Primary" if ("deposited" in near or "dryad" in d or "Our data" in near) else "Secondary"

def f1(pred):
    tp = len(pred & gold); fp = len(pred - gold); fn = len(gold - pred)
    p = tp / (tp + fp) if pred else 0.0; r = tp / (tp + fn)
    return tp, fp, fn, round(2 * p * r / (p + r), 3) if tp else 0.0

for name, cands in [("extract everything", extract_all), ("label-source lookup", None)]:
    pred = set()
    for aid, text in papers.items():
        ids = extract_all(text) if cands else lookup(aid, text)
        pred |= {(aid, d, type_rule(aid, d, text)) for d in ids}
    print(f"{name:20s} TP,FP,FN,F1 = {f1(pred)}")

# A right dataset with the wrong type is one FP and one FN at once:
flipped = (gold - {("A1", "GSE11111", "Secondary")}) | {("A1", "GSE11111", "Primary")}
print(f"{'one type flipped':20s} TP,FP,FN,F1 = {f1(flipped)}")
```

```console
extract everything   TP,FP,FN,F1 = (4, 3, 0, 0.727)
label-source lookup  TP,FP,FN,F1 = (4, 0, 0, 1.0)
one type flipped     TP,FP,FN,F1 = (3, 1, 1, 0.75)
```

The extractor finds every real dataset and still loses 0.27 F1, because the gene ID, the GO term and the methods-paper DOI all look like datasets to a regex. The lookup never sees them. The real lookup was not perfect (19 false positives and 23 misses on DOIs), but its errors were the label's own errors, the only kind the metric forgives.

The second half of the trick is the type step. Here it is in miniature, again illustrative, not the team's code: three metadata features decide a DOI without reading a sentence, and the family majority cleans up per-mention LLM votes.

```python
# Illustrative toy, not the team's code: 1st place's two type decisions in miniature.
# DOI lane: type from metadata alone (who made the dataset?), no sentence read.
# Accession lane: per-mention LLM votes, then each family takes its majority within the article.
from collections import Counter

def surnames(names):
    return {n.split(",")[0].strip().lower() for n in names}

def doi_features(paper, dataset):
    a, b = surnames(paper["authors"]), surnames(dataset["authors"])
    overlap = len(a & b) / len(b)                       # share of dataset authors on the paper
    ta, tb = set(paper["title"].lower().split()), set(dataset["title"].lower().split())
    title_sim = len(ta & tb) / len(ta | tb)             # Jaccard on title words
    year_gap = paper["year"] - dataset["year"]
    return round(overlap, 2), round(title_sim, 2), year_gap

paper = {"authors": ["Barbieux, M", "Uitz, J", "Organelli, E", "Claustre, H"],
         "title": "particulate backscattering and chlorophyll from a global argo database", "year": 2018}
own   = {"authors": ["Organelli, E", "Barbieux, M", "Claustre, H"],
         "title": "a global bio-optical database from argo float measurements", "year": 2016}
other = {"authors": ["Smith, A", "Lee, K"],
         "title": "world ocean atlas temperature climatology", "year": 2013}
for name, d in [("own deposit", own), ("reused atlas", other)]:
    ov, ts, gap = doi_features(paper, d)
    guess = "Primary" if ov >= 0.3 or ts >= 0.3 else "Secondary"   # stand-in for the CatBoost split
    print(f"{name:13s} author_overlap={ov:.2f} title_jaccard={ts:.2f} year_gap={gap}  -> {guess}")

llm_votes = {"GSE70001": "A", "GSE70002": "A", "GSE70003": "B", "SAMN0100001": "A"}   # A=Primary, B=Secondary
family = lambda acc: "GEO" if acc.startswith("GSE") else "BioSample"
majority = {f: Counter(v for a, v in llm_votes.items() if family(a) == f).most_common(1)[0][0]
            for f in {family(a) for a in llm_votes}}
for acc, v in llm_votes.items():
    final = majority[family(acc)]
    flag = "  (flipped by family majority)" if final != v else ""
    print(f"{acc:12s} llm={v} final={'Primary' if final == 'A' else 'Secondary'}{flag}")
```

```console
own deposit   author_overlap=1.00 title_jaccard=0.42 year_gap=2  -> Primary
reused atlas  author_overlap=0.00 title_jaccard=0.00 year_gap=5  -> Secondary
GSE70001     llm=A final=Primary
GSE70002     llm=A final=Primary
GSE70003     llm=B final=Primary  (flipped by family majority)
SAMN0100001  llm=A final=Primary
```

The first two lines are the whole argument for CatBoost on DOIs: a dataset whose authors are the paper's authors is Primary, and that fact lives in two registry records, not in the sentence "data are available at...". The real model learned thresholds over many such features from 302 labelled pairs. The last four lines show the family rule doing what a per-mention model cannot: one GEO series voted Secondary from a thin snippet, and the article's other two GEO series outvote it.

**Assessment.** Retrieval from the label source carries most of this win, and every top-10 team had it, so it explains the gold band, not first place. What separated Ali and Kea was routing each sub-problem to the cheapest tool that could see its signal: a tree on author overlap for DOIs (0.87 OOF type F1 from 302 examples, no GPU), a constrained 32B model for accession context, and a one-line majority rule to stabilise it. That routing transfers to any extraction job: ask what evidence decides the label, then pick the model that can read that evidence. The fragile part is the hand-picked family whitelist and the "no accessions when DOIs exist" switch, both chosen partly by leaderboard probing and both specific to how this host built its labels; the 0.090 public-to-private fall of the accession lane is the price of that fit. The durable part is the DOI lane, which lost only 0.012 and would work unchanged on next year's papers as long as DataCite keeps recording deposits.

## 8. The top 10, one by one, then every other writeup

1st place is section 7. Here are ranks 2 to 10, each with what they did, why it worked here, how it ran and what it bought, followed by the rest of the field.

### 2nd: Mohsin and Nikhil, recall first, rules second, models last

**What.** They noticed early that the labels looked machine-made (some accessions from one table were labelled and their neighbours not, and Dryad versions appeared that were not in the paper), and went hunting for the machine. DOIs: the Data Citation Corpus (v2 validated best) plus the DataCite Public Data File 2024, a superset that alone gave **100% candidate recall** on train. Precision came from three cuts: drop figshare, CCDC and HEPData (tagged Missing in train), keep only IDs a whitespace-tolerant regex finds in the PDF or XML, and strip Dryad version tags. That reached **0.964** type-agnostic F1 on train. Accessions: Europe PMC mined terms, again 100% recall, minus families the labels never contain (`hgnc`, `gca`, `go`, `rrid`, then every other `:`-style family such as ChEBI and EFO), minus accessions in articles with a DOI. The 29 remaining false positives included 25 SAMN IDs from one article's online-only table, so a rule removed those (+0.003 public, +0.004 private). Stage-one accession F1: **0.98**.

Then four type rules: SAMN and EMDB are Primary; for a DOI cited by several papers, the earliest citer by publication date is Primary and the rest Secondary; an `isSupplementTo` relation in DataCite is Primary; more than four same-repository DOIs, or more than four DOIs around the mention, are Secondary. Score: **0.869 public, 0.739 private**, gold with no model.

![Second place private F1 ladder: lookup plus five rules scores 0.739, already gold; MedGemma-4B LoRA lifts it to 0.784 and BiomedBERT to 0.786](/imgs/blogs/kaggle-make-data-count-solutions-9.webp)

Then the models. Mohsin fine-tuned **MedGemma-4B with LoRA** for DOI type on at most 2,048 tokens: the context around the first match plus the top three 1,024-character chunks of the paper ranked by BM25 against the dataset's DataCite abstract. With that model and only the `isSupplementTo` rule kept, the team scored 0.880 public and **0.784 private**. Nikhil trained two **BiomedBERT** classifiers, one per ID kind, on competition labels plus Roderic Page's. Small data made them unstable (one fold converged at epoch 2, another not after 10), and three tricks fixed it: replace every other ID with "other dataset id" and mark the target, a batch size of 256, and thresholds picked on multi-seed averaged out-of-fold predictions. The DOI model used a 150-character window, the accession model 300, because DOIs overfit on wider context. Mohsin's own accession model scored 0.91 out of fold and much lower on the leaderboard, which he reads as a bug or overfit. For LoRA mechanics, see [debugging LoRA and PEFT](/blog/machine-learning/debugging-training/debugging-lora-and-peft).

**Why it worked.** Recall was free once the sources were found, so all effort went into precision cuts that mirror the label process. The BM25 retrieval against the dataset abstract is the clever bit: it finds the paragraph where the paper describes *that* dataset, which is where ownership shows.

**Assessment.** The models were worth 0.047 on top of a 0.739 rule base, and almost all of it (0.045) came from the DOI model. This is the most honest ladder in the competition and the best template for real work: measure the rule baseline, then make every model pay for itself. Compared with 1st place, the weak point is that MedGemma had to infer authorship from prose that CatBoost read directly from registry fields.

#### 2nd place's code: what the repo shows

The team's [repository](https://github.com/mohsinkhn/kaggle-finding-data-references-solution) (MIT) is public, which the writeup does not make obvious. Its README reproduces the first stage on train, type ignored:

| Stage 1 | Precision | Recall | F1 | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- |
| DOI | 0.972 | 0.957 | 0.964 | 311 | 9 | 14 |
| Accession | 0.995 | 0.970 | 0.982 | 382 | 2 | 12 |

So the 100% candidate recall holds before the filters; the precision cuts give back 14 DOIs and 12 accessions, and accession false positives end at 2, not the 29 seen before the online-only rule. The DOI matcher is special-cased per repository: Zenodo also accepts the previous record number as a version proxy, Dryad strips `.1` to `.4`, and PANGAEA drops the last two characters before matching. One limit hides in `get_accession_candidates_v2.py`: accession candidates are built only from articles that have an XML file, so a PDF-only article gets none.

![2nd place's DOI context builder: the paper is cut into overlapping 1,024-character windows, the first is always kept, BM25 hits for the dataset abstract and the ID string are chosen with neighbours suppressed, and at most four windows go to MedGemma-4B](/imgs/blogs/kaggle-make-data-count-solutions-25.webp)

"Top three chunks by BM25" is also a simplification. The code in `prepare_context_text.py` (window 1,024, stride 512, k1 = 1) searches twice, for the DataCite abstract (top 10) and for the ID strings (top 2, scores multiplied by 20), then selects:

```python
    scores = [*[sc * 20 for sc in scores2.flatten().tolist()], *scores1.flatten().tolist()]
    results = [*results2.flatten().tolist(), *results1.flatten().tolist()]
    scores = [100000] + scores
    results = [candidates[0]] + results
    sorting_indices = np.argsort(scores)[::-1]
```

Line by line: ID-string hits are boosted by 20 so they outrank abstract hits; the article's first window is prepended with a score of 100,000, so the title and author block is always there; the merged list is sorted, and the loop that follows skips any window adjacent to one already taken, up to four. That guaranteed first window matters: it hands MedGemma the byline, which partly answers the point that it had to infer authorship from prose.

Training is Unsloth plus LoRA on the attention and MLP projections, batch 8, one epoch by default, four folds, with a single Y or N token as the label. The prompt is one definition of primary, the article DOI, the excerpts and the ID. The published [BiomedBERT checkpoints](https://www.kaggle.com/datasets/nikhilmishradev/doi-rdm-page-v2) (CC0, apparently the DOI model, going by the name) show 12 epochs of only two optimiser steps each, so a few hundred training rows, with best evaluation loss from 0.257 to 0.402 across five folds; the head has three outputs, which the writeup does not explain. In the comments Mohsin says only `isSupplementTo` among the DataCite relations was reliable, and Nikhil says a larger LLM in place of BiomedBERT "did not help much".

### 3rd: BRBR, an encoder, stabilised

**What.** Arc144 and tomirol matched regex candidates against the 2024 DataCite dump and Europe PMC terms, falling back to the XML only when the PDF text had no hit, took article metadata from the 2025 Crossref dump, and dropped figshare DOIs, `GCA_`, `HGNC:` and `rs` IDs. When an article had both kinds, the writeup says they dropped the DOIs, the mirror of 1st place's choice and also a leaderboard gain (the published code is a count-based switch; see below). Rules came first: Dryad DOIs and SAMN Primary; a DOI whose title or author list is close to the paper's by string edit distance is Primary; an accession cited more than five times in Europe PMC is Secondary; a DOI with five or more citations is Secondary.

![Third place triage of five illustrative candidates: Dryad, SAMN, title-match and Europe PMC citation-count rules decide four, a 6-fold DeBERTa-v3-large decides the rest](/imgs/blogs/kaggle-make-data-count-solutions-10.webp)

The rest went (in the published notebook, only the accessions) to a **6-fold DeBERTa-v3-large** (StratifiedGroupKFold by type and article) with a binary head, reading the 1,000 characters around the citation, the article's first 500 characters, and paper and dataset titles. Two T4s ran two folds at a time and the six predictions were averaged. Qwen2.5-7B with a classification head was unstable throughout training; DeBERTa was faster and better once stabilised with gradient clipping and a weight EMA (decay 0.9995, starting after 50 steps), which the writeup credits with much smoother curves on the small, noisy set.

**Why it worked.** They put effort on typing because of the metric: a found dataset with the wrong type is two errors, while a missed one is one. Citation counts are a cheap prior for reuse (a widely cited dataset is rarely this paper's own), and the title and author match is the ownership signal every top team found. A classification head also gave them a tunable threshold, which a generative zero-shot model does not.

**Assessment.** A podium with no LLM in the final pipeline is the cleanest evidence for this post's thesis: once rules have taken the easy rows, a DeBERTa-large encoder is enough for the rest, and its 6-fold ensemble beat zero-shot prompting in their tests. EMA plus clipping is the most transferable trick in the competition for anyone fine-tuning on a few hundred noisy rows. The drop-DOIs choice as written, opposite to 1st and 2nd place, shows how competition-specific that switch was: both directions helped because the label sets barely overlap, not because either ID kind matters more.

#### 3rd place's public notebook differs from the writeup

BRBR's [inference notebook](https://www.kaggle.com/code/tomirol/mdc-final-sub) ("MDC Final sub") is public, with the [six DeBERTa folds](https://www.kaggle.com/datasets/arc144/mdc-debertas-new) and [lookup tables](https://www.kaggle.com/datasets/tomirol/mdcdatasetv3). The API does not show whether it is the exact scored version, and no training code is out. What the code does:

- **DeBERTa never types DOIs.** `to_predict = acc_df`, and the DOI line is commented out. A DOI that no rule decides is filled in as Secondary.
- **The accession threshold is a quota.** The 10% of model-scored accessions with the lowest Secondary probability become Primary; in the public run that cut fell at 0.006.
- **The citation-count rules differ by kind:** a DOI with five or more citers is Secondary, an accession only with more than **10** corpus citations. A DOI whose dataset title is unlike the article title (`fuzz.WRatio` under 40) and has more than one citer is also Secondary, a rule the writeup omits.
- **"Drop the DOIs" is a count switch:** two or more DOIs beat the accessions; at most one DOI plus two or more accessions means the accessions win, and with one DOI and one accession the DOI stays.
- **An unmentioned majority vote:** in articles with no DOI, every prediction takes the article's majority type.

```python
    # acc_threshold = 0.5
    acc_threshold = acc_df['secondary_probs'].quantile(0.1) # 0.738
    print("acc threshold", acc_threshold)
    acc_df.loc[acc_df['secondary_probs'] >= acc_threshold, 'type'] = 'Secondary'
```

From cell 7 of the [notebook](https://www.kaggle.com/code/tomirol/mdc-final-sub) (licence as Kaggle's Apache 2.0 default, unverified). The fixed 0.5 cut is commented out; `quantile(0.1)` picks whatever probability separates the bottom tenth, and everything at or above it is Secondary. The comment `0.738` is a stale value from another run. A quota encodes a belief about the base rate ("about one accession in ten is new") and ignores how calibrated the model is. It is robust to a miscalibrated ensemble and wrong on any split whose Primary share differs.

![3rd place train ablation: rules alone with blanks score 0.357, adding DeBERTa on accessions with a Secondary default 0.826, article majority 0.837, against a mention-only ceiling of 0.945; accession Primary F1 is only 0.525](/imgs/blogs/kaggle-make-data-count-solutions-24.webp)

The notebook prints its own ablation on train (articles with "Missing" labels removed; DeBERTa is scored on data it trained on, so read it as optimistic):

| Stage | Triple F1 | TP / FP / FN | with gold DOI types | with gold accession types |
| --- | --- | --- | --- | --- |
| Rules only, undecided left blank | 0.357 | 258 / 469 / 461 | 0.481 | 0.820 |
| + DeBERTa on accessions, blanks to Secondary | 0.826 | 597 / 130 / 122 | 0.869 | 0.902 |
| + article majority | 0.837 | 605 / 122 / 114 | 0.880 | 0.902 |

The first jump is mostly filling blank types, so it does not measure the model. The sharper numbers are per class after post-processing: DOI Primary F1 0.912, DOI Secondary 0.863, accession Secondary 0.932, accession **Primary 0.525** (26 right, 19 false, 28 missed). Before the model ran, DOI Secondary F1 was 0.513; the blanket Secondary default, not a network, took it to 0.863. Fold validation accuracy also spans 0.83 to 0.98, so the six-fold average hides large disagreement. **Assessment:** this podium rests on rules and class priors more than on DeBERTa, and rare-class accession typing remained the unsolved part.

### 4th: NVIDIA, an agent as labeller and a cascade as budget

**What.** Raja Biswas, Ahmet Erdem and David took DOIs from corpus v3.0 (minus the `czi` source, HEPData, CCDC and figshare) and accessions from Europe PMC terms (minus GCA, GO, HGNC, RRID and NCT), both kept only if present in the text, with a regex plus LLM-filter fallback for articles the corpora missed. Their distinctive move was the labels. A tool-calling agent with keyword and semantic search tools read Europe PMC open-access articles, some over 50,000 tokens, gathered evidence and wrote synthetic type labels ([agent thread](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606752)). Qwen2.5 models warmed up on that set before fine-tuning on the 524 training PDFs, which consistently improved local validation and the leaderboard by about **+0.02**. A few more models were trained with Qwen2.5-72B pseudo-labels for ensemble diversity; mentions were capped at 24 per article so tables of 32+ accessions did not dominate; IDs were masked as `<mask_i>`; checkpoints were averaged with EMA. One model typed both DOIs and accessions from the first 1,400 characters, mention snippets, the data-availability section, snippets around other DOIs and, for long tables, headers and footers.

![Fourth place uncertainty cascade drawn as a funnel: Qwen2.5-14B sees every candidate, the uncertain 50 percent of DOIs and 20 percent of accessions go to Qwen2.5-32B, and the hardest 10 percent go to Qwen2.5-72B](/imgs/blogs/kaggle-make-data-count-solutions-7.webp)

At inference, nine families that the synthetic labels showed to be mostly reused (CATH, AlphaFold, Cellosaurus, ChEMBL, dbGaP, IGSR, Pfam, Reactome, RefSeq) were set to Secondary without a model call. (The published code differs on several of these figures; see below.) Accessions were removed when the article had DOIs in its data-availability section or its Primary DOI probabilities summed above 0.8, a soft version of 1st place's switch. Then the cascade: fine-tuned 14B labels everything, its uncertain half of DOIs and fifth of accessions go to fine-tuned 32B, and only the hardest 10% reach fine-tuned 72B.

**Why it worked.** With 524 noisy PDFs, data was the binding constraint, and an agent that can search a 50k-token article is a better labeller than any snippet classifier. The cascade spends 72B compute only where 14B hesitates, which is how a 72B model fits a 9-hour notebook.

**Assessment.** The strongest modelling in the field took public 1st (0.91837) and private 4th (0.76788): it fell 0.150, more than the winners' 0.094. My reading is that agent labels taught the models what a careful reader thinks, while the answer key rewarded agreeing with a text miner, so the extra skill had less to buy. The agent-as-labeller and the cascade are the two ideas here most worth carrying into production, where the labels are what a careful reader thinks.

#### 4th place's repository: the agent, the data and the real cascade

The [repo](https://github.com/rbiswasfc/mdc-4th-place-solution) (MIT, (c) 2025 Raja Biswas) carries the labelling agent, training configs and links to the inference notebook and [datasets](https://www.kaggle.com/datasets/conjuring92/mdc-type-synthetic-v1); there is also an [agent demo](https://www.kaggle.com/code/conjuring92/mdc-tool-calling-agent-demo). The budget was 8 x H100 80 GB for training and two T4s for inference; no training hours or API cost are stated.

**The agent.** The released [`labelling_agent.py`](https://github.com/rbiswasfc/mdc-4th-place-solution/blob/main/code/labelling_agent.py) calls `gpt-5`, which the writeup never names. It has a regex keyword search and an embedding search (all-MiniLM-L6-v2) over 1,600-character chunks, hides chunks already seen, allows 32 steps and 32 tool calls, and after each tool round injects "Reflect on what you've learned". It labels all pre-detected IDs of one article in one call as Primary, Secondary or None, and its prompt says any shared author means Primary by default. So the teacher was told to apply the ownership rule that the rule-based teams coded by hand.

**The data**, counted from the released files: 34,388 synthetic labels over 9,112 articles (Secondary 20,298, Primary 11,806, None 2,284). The fine-tuning mix holds 10,271 rows: 2,271 from the competition and 8,000 synthetic ones carrying **soft three-class probabilities** such as [0.76, 0.03, 0.21], so the final stage distils from a model's predictions, not the agent's hard labels (which model is not stated).

**Training.** LoRA on Qwen2.5-14B and 32B (r = 32, alpha = 64), one warm-up epoch on the synthetic mix and one continuation epoch on the soft mix; 72B in 4-bit with r = 16 and no warm-up. The head is just the next-token logits of the letters A, B, C with soft-label cross entropy:

```python
        logits = self.get_logits(input_ids, position_ids, end_idxs)

        loss = None
        if labels is not None:
            loss = -torch.mean(torch.sum(torch.log_softmax(logits, dim=-1) * labels, dim=-1))
```

From [`mdc_model.py`](https://github.com/rbiswasfc/mdc-4th-place-solution/blob/main/code/llm_classify/mdc_model.py) (MIT). `end_idxs` finds each sample's last token inside a packed batch; `log_softmax` is over three letters only; `labels` is a probability vector, so the same line serves hard and soft targets.

![4th place cascade as published in the notebook: 14B types everything, the most uncertain 60 percent of DOIs and 40 percent of accessions go to 32B, 5 percent of those go to 72B, and the final probability averages all stages with 32B counted twice](/imgs/blogs/kaggle-make-data-count-solutions-26.webp)

**The router.** The notebook version I read does not match the writeup's 50% / 20% / 10%:

```python
    oof_df["null_p"] = oof_df["probs"].apply(lambda x: x[2])
    oof_df = oof_df[oof_df["null_p"] < 0.9].reset_index(drop=True)
    oof_df["diff"] = oof_df["probs"].apply(lambda x: abs(x[1] - x[0]))

    n_samples = int(len(oof_df) * frac)
    n_samples = max(1, n_samples)

    uncertain_df = oof_df.sort_values(by="diff").head(n_samples).reset_index(drop=True)
```

From `prep_difficult.py` in the [inference notebook](https://www.kaggle.com/code/conjuring92/mdc-a12-mdc-pipeline) (repo MIT; notebook licence not shown). Rows already confident they are not data (`null_p` of 0.9 or more) never escalate; the rest are ranked by how close Primary and Secondary are, and the closest fraction moves up. `frac` is 0.6 for DOIs and 0.4 for accessions into 32B, then 0.05 of that set into 72B, about 3% and 2% of all rows. The bigger model does not overwrite the smaller one either: final probabilities average [72B, 32B, 32B, 14B] over whichever stages saw the row, so 32B counts twice. The README names an earlier notebook version (260735888) as the best selected one, so the scored run may match the writeup; I could not check.

**Other places the code differs.** Five families are forced Secondary without a model call (AlphaFold, Cellosaurus, ChEMBL, IGSR, Pfam), not nine. The 24-mention cap is a training-data cap; at inference at most 8 accessions per article and family are typed, and the rest receive their **mean probability**, a cheaper cousin of 1st place's majority vote. A second filter model (Qwen2.5-1.5B) screens only regex candidates, with thresholds 0.3 for DOIs and 0.1 for accessions. The code has EMA behind a flag that no released config sets, so the writeup is the only evidence it was on.

**Ablation.** Only one is published: agent warm-up added about +0.02 on local validation and leaderboard. Nothing isolates the cascade or the soft labels. Raja also wrote that they considered fine-tuning on agent trajectories followed by reinforcement learning, and did not do it.

### 5th: cm391, rebuild what the labeller saw

**What.** mccocoful titled his post "standing on the shoulders of giants". Mid-competition, keakohv (half of the eventual winners) described the DOI lookup in a public comment, and a host comment confirmed that mentions came from the citation corpus and Europe PMC and that labellers typed from the PDF. He downloaded every accession, built an article-to-dataset table, and filtered the families that appear in train articles but never in the labels (the hardest was Europe PMC's generic `gen` file, solved by dropping every prefix that hit train but not the labels). That CPU-only notebook scored **0.82 public, 0.70 private** and he published it.

Then he reconstructed the human labeller's view from the XML: find the element holding the ID, and if it has a tag id, collect every place that id is referenced. That rescues IDs that sit only in a table or the reference list. For a table he kept only the row containing the ID.

![Illustrative paper XML for fifth place: only the matching table row and the sentences citing Table 2, plus registry metadata, go into the Owner, User or None prompt](/imgs/blogs/kaggle-make-data-count-solutions-11.webp)

Only DOIs and SAMN went to the LLM, because they split roughly 50/50; most other families are simply Secondary. Registry metadata for both sides (dataset title and authors, article title, authors and date) joined the prompt, with an Owner / User / None rubric ("usually one author overlap is enough to assume Owner"). Qwen2.5-32B-Instruct-AWQ and Qwen3-32B-AWQ answered in `\boxed{}` and majority-voted with his CPU rules. A last filter dropped accessions in articles whose DOI also appears in Europe PMC's mined terms; it did not move the leaderboard, but he trusted his CV, which he says stayed stable all competition.

**Why it worked.** The labellers decided type by reading the PDF around the ID. Giving the model exactly what they read, the referencing sentence and the right table row, instead of a fixed character window, aligns the model's evidence with the label's. The metadata line about one author overlap is the ownership signal again, stated as an instruction.

**Assessment.** No training at all: the gain came from context, not weights, and two prompted 32B models plus rules reached the money. This is the most transferable solution for practitioners without GPUs to fine-tune on, and his public CPU notebook seeded much of the gold band. Its limit is that it depends on structured XML, which not every article had.

#### 5th place's CPU notebook, line by line

The [CPU notebook](https://www.kaggle.com/code/mccocoful/mdc-cpu-submission) and its [helper package](https://www.kaggle.com/datasets/mccocoful/my-whls) are public (the cleaned corpus file it reads is not, so it does not rerun from public files, and the LLM ensemble notebook is not among his public kernels). It is blunter than the writeup suggests: whole families are removed, including PDB, GEO, RefSeq and NCT; articles with more than 40 candidate IDs are dropped entirely; DOIs are matched by suffix (last path segment, with `\s*` allowed between characters) across PDF and XML. Typing is two rules:

```python
def assume_type(x):
    secondary_doi_families = "|".join(["10.15468", "10.3886", "10.5066", "10.5067", "10.7937"])
    return (
        pl.when(
            pl.col(x).str.contains(r"(?i)^(:?https://doi.org|SAMN)")
            .and_(~pl.col(x).str.contains(rf"(:?)({secondary_doi_families})"))
        )
        .then(pl.lit('Primary'))
        .otherwise(pl.lit('Secondary'))
        .alias('type')
```

From cell 10 of the [notebook](https://www.kaggle.com/code/mccocoful/mdc-cpu-submission) (licence unverified). A DOI or BioSample ID is Primary unless its prefix belongs to GBIF, ICPSR, USGS, NASA or TCIA, archives whose DOIs are nearly always reused; everything else is Secondary. Its own log on train gives mention F1 **0.950** (688 TP, 41 FP, 31 FN) and typed F1 **0.822** (595 / 134 / 124) in about 72 seconds on CPU: the two-line rule costs 0.13, which is the budget the LLMs were fighting for. The [newer package](https://www.kaggle.com/datasets/mccocoful/mdc-code-v3) has the XML context extractor: a hit in a table becomes the header row plus only the rows containing the ID, the caption and every paragraph citing that table; a hit in the reference list becomes the paragraphs citing that entry.

### 6th: Team, a rule list in the right order

**What.** cakiki, conormacamhlaoibh and samson8 (public 2nd) took all DOIs and the `eupmc` accessions from corpus v4 (minus GCA, HGNC and dbGaP) plus Europe PMC terms (minus GO, RRID and OMIM). A DOI was kept only if its unnormalised form appeared in the PDF; for Dryad, Zenodo and F1000 they also accepted the unversioned DOI, the equivalent Zenodo record URL or the base record. Accessions could match PDF or XML, SAMN only the PDF. eLife articles got special handling from a train observation. Everything was typed by **ordered rules**, with no LLM and no classifier trained for the task.

![6th place DOI rules run as eight successive overwrites, so a DOI stamped Primary by default can be restamped Secondary for crowding and Primary again on author overlap; the last rule that fires wins](/imgs/blogs/kaggle-make-data-count-solutions-23.webp)

DOIs default to Primary. Four rules make them Secondary: a later citer of a DOI that several articles cite on different dates; a DOI that occurs only in the reference section; more than four DOIs in the article; paper authors that do not overlap the reference printed right after the DOI. Three make them Primary: a Dryad, Zenodo or F1000 DOI; paper authors named in the same sentence (a self-citation); a deposit phrase such as "we have deposited" in that sentence. The writeup says the rules are checked in this order. The [published submission notebook](https://www.kaggle.com/code/conormacamhlaoibh/mdc-final-submissions) (a team member's; licence not stated, and I could not confirm it is the scored version) shows what that means: each rule **overwrites** the label, so later rules beat earlier ones, and the figure above follows the code. Accessions default to Secondary and become Primary for SAMN (one final submission) or SAMN near a BioSample or BioProject phrase (the other), and for any accession sharing a sentence with a deposit phrase.

The notebook adds details the writeup lacks. A [DistilBERT NER model](https://www.kaggle.com/models/conormacamhlaoibh/distilbert-ner) reads author names from the top of each paper, and those names drive both author rules (the thresholds are one shared author, or two when the paper has ten or more). DOIs that matched only through a version variant and were still on the default at the end are dropped. figshare DOIs are skipped outright. The "first citer is Primary" rule for accessions is, as far as I can read it, dead code (its Primary map is built from rows already filtered to later dates), and the deposit-phrase SAMN variant is commented out in this version, which makes every SAMN Primary.

**Why it worked.** Each rule encodes one label-process fact: time (first citer owns), location (reference-list mentions are reuse), crowding (many DOIs means a survey of others' data) and ownership (author overlap, deposit verbs). Probing also showed some families (NCT, EudraCT, EBiSC, ChEBI, EFO) lived only in the private split; both final submissions scored the same private, so those articles were sparsely labelled.

**Assessment.** Private 0.75866 with a page of rules and a small NER model, ahead of four LLM-heavy gold teams, and every rule is auditable. It fell from public 2nd, so some rule choices fit the public 30%, but less than the LLM layers of ranks 11 to 15. For production data-citation tooling, this is the version you would ship first.

### 7th: 反卷局重新起航, Gemini as teacher

**What.** Recall came from corpus v4 DOIs (kept if present in the article) and Europe PMC accessions, which they found contained every training accession. Filters dropped `GCA_`, `GO:`, `HGNC:`, `RRID:`, NCT, purely numeric IDs and anything containing `/` or `:`. Submitting accessions only, with SAMN Primary and everything else Secondary, scored **0.783 public**. DOI type used author overlap where both author lists could be fetched; otherwise a 7B model distilled from Gemini labels on corpus v4 read the context. For accessions, Gemini labelled corpus v4 mentions plus train, and they distilled that into 7B and 14B classifiers and voted three models. The writeup gives no recipe, but a teammate's public adapters ([14B IDs](https://www.kaggle.com/datasets/pingfan/mdc-14b-ids-lora), [7B DOIs](https://www.kaggle.com/datasets/pingfan/mdc-7b-dois-lora), [3B DOIs](https://www.kaggle.com/datasets/pingfan/mdc-3b-dois-lora), [a 7B judge and a 32B Coder DOI adapter](https://www.kaggle.com/datasets/pingfan/mdc-judge-lora)) show Qwen2.5 Instruct bases with rank-64 LoRA; which of them voted in the final is not recorded.

![Seventh place: Gemini labels distilled into three local classifiers; illustrative votes show the two strategies disagreeing on SAMN and EPI IDs](/imgs/blogs/kaggle-make-data-count-solutions-13.webp)

Two vote strategies. Strategy 1 fixes SAMN to Primary and GISAID `EPI` IDs to Secondary and takes the majority on the rest. Strategy 2 makes SAMN Primary if any model says so and EPI Secondary if any model says so. Strategy 1 won public, strategy 2 won private, and they kept strategy 2. An unselected run that looked up authors for `EPI_` IDs scored 0.850 public and **0.771 private**, above their final 0.75232.

**Why it worked.** Like 4th place, they solved label scarcity with a strong external model as labeller, and kept only the distilled small models inside the notebook. The author lookup again carried the DOIs.

**Assessment.** The unselected EPI run is the lesson: the author-ownership signal, extended to one more family, was worth more (about +0.019 private) than the whole distillation stack's vote tuning. Distilling a frontier model into 7B and 14B classifiers is a sound recipe when an API is allowed offline and not at inference, but here its labels shared the problem of 4th place's agent: they describe what a reader thinks, not what the text miner recorded.

### 8th: zhang2dog, give the model the table

**What.** A solo entry with the shortest writeup in the top 10. DOIs: a whitespace-tolerant regex (`10\s*\.\s*\d{4,9}\s*/\s*\S+`) extracted candidates, the Data Citation Corpus filtered them, and a **fine-tuned Qwen2.5-32B-Instruct** typed them from the abstract, data section and DOI context; fine-tuning raised the leaderboard (recipe not stated). Accessions: a long regex covering more than 25 families (ArrayExpress, BioSample, GEO, PDB, ChEMBL, GISAID, RefSeq, the ENA and GenBank patterns, with families such as HGNC, ChEBI and NCT commented out) extracted candidates, Europe PMC filtered them, and the same 32B model, prompted rather than tuned, typed them.

![Illustrative table with an accession in one row: caption, headers, footnote and three rows either side, plus abstract and data section, go to Qwen2.5-32B-Instruct](/imgs/blogs/kaggle-make-data-count-solutions-14.webp)

The accession prompt is the distinctive part. Besides the sentence context, abstract and data section, it carried **table information**: caption, footnote, headers, and three rows before and after the row holding the ID. He credits prompt engineering of this kind for the accession gain.

**Why it worked.** Many accessions sit in tables with no sentence around them, so a prose window says nothing about whether the paper produced them. Caption and headers say what the column is ("Samples sequenced in this study" against "Reference genomes used"), and neighbouring rows show whether the ID is one of a batch the authors generated.

**Assessment.** Regex-then-filter is equivalent to corpus lookup in outcome: the filter, not the regex, decides precision, so his candidates were close to everyone else's. His edge was table-aware context, the same insight as 5th place's matching table row, arrived at independently. The writeup reports no ablation, so how much of 0.74574 the table context carries is unknown. It is the cheapest idea here to transfer: any document classifier that sees table cells should see the caption and headers too.

### 9th: Geremie Yeo, a rule and an embedding gate

**What.** Solo gold. For accessions (corpus v4 `eupmc` rows) he read most training PDFs, found no pattern a classifier could learn from such noisy labels, and wrote a rule: Primary if the sentence containing the ID says "deposit" or "submit", which captures about **95%** of Primary accessions. False hits, where the keyword appears but the sentence is about something else, were removed by an embedding gate.

![Ninth place embedding gate: cosine similarity to a seed deposition sentence, threshold 0.667; deposit sentences stay Primary, table noise and submitted false hits fall below](/imgs/blogs/kaggle-make-data-count-solutions-15.webp)

The gate embeds the sentence with Qwen3-Embedding-0.6B and compares it with a seed sentence copied from a real deposition statement ("The following information was supplied regarding the deposition of DNA sequences... GenBank: PRJNA664798. BioSample: SAMN16233641..."). He set the threshold at 0.667 so that it matched every training sentence of the "deposited in X under accession Y" form but nothing from tables, he explained in the comments. Training articles with 74, 89 and 111 false positives from ENA and protein IDs led him to cap those predictions (64 per article in the writeup), and IDs inside a printed range such as `KT123456-KT123489` were deleted. DOIs (corpus v3) went through a zero-shot Qwen2.5 chain: 7B extracts the DOI links with context, 32B extracts title, authors and year from the paper's start, 32B decides data versus literature, then 32B decides Primary versus Secondary; Dryad is always Primary.

**Why it worked.** The rule matches how depositing authors write, and the gate turns "contains a keyword" into "reads like a deposition statement", which is a better proxy for what the labellers marked Primary. Testing frontier models first was a cheap ceiling check: GPT-5, Claude 4 and Grok 3 scored no better than Qwen2.5-32B on his validation, so fine-tuning could not be the lever and he spent the time on context instead.

**Assessment.** His final pick scored 0.797 public and 0.745 private; the other selected run, forcing all BioSample and BioModels to Primary, had 0.853 public and only 0.729 private, a public-fit trap he avoided by one choice. Best unselected: 0.750. He was stuck at 0.64 public for a week and reached 0.82 in five days by debugging, not by changing models ([code](https://github.com/bogoconic1/9th-place-kaggle-mdc-finding-data-references)). The embedding gate is the transferable idea: a one-shot semantic filter on top of a keyword rule, with one hyperparameter you can tune by eye.

#### 9th place's repo and notebook

The [repo](https://github.com/bogoconic1/9th-place-kaggle-mdc-finding-data-references) and [notebook](https://www.kaggle.com/code/yeoyunsianggeremie/9-mdc-final-solution-notebook) show a finer pipeline than the writeup (the README says MIT but the repo has no licence file, so I paraphrase the code). The gate, as pseudocode:

```python
# pseudocode, paraphrased from the 9th-place repo
for each accession mention:
    chunk = previous sentence + current sentence cut right after the ID
    evidence = first chunk containing "deposit" or "submit"
    score = cosine(Qwen3-Embedding-0.6B(evidence), one example deposit statement), else 0
    type = Primary if score >= 0.667 else Secondary
```

So the keyword may sit in the sentence before the ID, and text after the ID is discarded, which keeps a following "we also used..." clause out of the embedding. The caps are per (article, repository), not a flat 64: PDB 16, GEO and RefSeq 32, ENA, UniProt and Ensembl 64, everything else 128, sampled at random with a fixed seed. Range deletion applies only to European Nucleotide Archive IDs, while a Secondary ID inside a range extracted for a Primary row is **promoted** to Primary. Four families (CAB, HPA, EPI and CVCL) also come from a regex independent of the corpus. On the DOI side, candidates come from a regex over a hand-listed prefix set and the 7B model only repairs each one; the first 32B pass has three classes (Data, Literature, Code). Nothing was trained.

### 10th: Khoi Nguyen, nothing beat probing

**What.** The shortest pipeline in the top 10, about 120 words of writeup. All DOIs from corpus v3; all accessions from corpus v4's `eupmc` rows; for an article missing from v4, match known prefixes in the text. All SAMN Primary. No model.

![Tenth place prefix whitelist: all SAMN Primary, and striking one unknown prefix gave +0.08 on both boards; public 19th to private 10th with no model](/imgs/blogs/kaggle-make-data-count-solutions-16.webp)

The work went into the prefix list for the fallback matcher. One accession prefix, the most common new one in his submission and one he could not identify, was worth **+0.08** on both boards when removed. The second most common new prefix was a "good" one he whitelisted. He says he built several modelling approaches and none beat probing. In a comment on his own thread he adds that his best LLM prompt asked whether the authors "owned" the dataset ID, applied only to DOIs and SAMN.

**Why it worked.** In articles the corpus did not cover, a prefix matcher is a stand-in for the text miner, and the label key only rewards the families the miner tagged. One prolific prefix the miner ignored added a block of false positives across many articles, so deleting it moved F1 by 0.08, more than the whole model contribution in 2nd place's ladder (0.047).

**Assessment.** Probing is normally the thing that sinks you in a shake-up, yet he climbed from public 19th to private 10th, so these probes generalised. My explanation is the size of the effect: a 0.08 shift on both boards is a structural fact about the label source, not noise in a 30% split, while the whitelists that sank the public leaders chased differences of a few thousandths. The transferable rule: trust a probe when its effect is large and agrees on both splits. Nothing here survives contact with a different labelling process, which is also true of every solution above it.

### Two signals the top 10 shared

![Venn of illustrative paper and dataset authors: overlap means Primary, none means Secondary, beside twelfth place's corpus-graph features in a Qwen2.5-72B prompt](/imgs/blogs/kaggle-make-data-count-solutions-17.webp)

**Ownership.** Twelve of 15 writeups typed DOIs by asking whether the dataset's authors overlap the paper's. 12th went furthest, writing corpus-graph features as text into a zero-shot Qwen2.5-72B-AWQ prompt with A/B logits; metadata lifted their DOI-only score from 0.333 to 0.345.

![Two date rules on a timeline: the earliest paper citing a DOI is Primary, later citers Secondary; a BioSample ID more than three years older than the paper is Secondary](/imgs/blogs/kaggle-make-data-count-solutions-18.webp)

**Time.** The first paper to cite a dataset is usually its owner (2nd's earliest-citer rule, 6th's earlier-date rule), and an old BioSample ID is usually reused (12th: Secondary after three years).

### Ranks 11 to 20 and every other writeup

**23 writeups found, all covered:** the competition's writeups tab lists 23 (15 from the top 20), and the 169 forum topics hold no other "Nth place" post. Grouped by approach:

- **Lookup plus rules, then an LLM that overfit (11, 15).** Have Hope (11th, public 3rd) added an LLM re-extraction for prefix matches and keyword gates before an LLM for accessions; they say the gates were the overfit part and an unselected pure-LLM run did better. "idk" (15th, public 4th) matched authors for every family using DataCite, BioSample and GEO metadata plus GROBID, and believes extending that to GSE cost him.
- **Lookup plus a big prompted model (12, 13, 24, 40).** 12th is above; a member's [Japanese review](https://zenn.dev/mkj/articles/0d42ec3db44749) says they inspected data against metadata by hand, trained no type classifier and see that as what separated them from the top (their [institute's announcement](https://matsuo-institute.com/2025/09/813/) confirms the gold). RB, NB, BD (13th) used GROBID XML for DOI context and the provided XML for accessions, Qwen2.5-32B under [vLLM](/blog/machine-learning/inference-frameworks/vllm-deep-dive), and left an unselected gold submission exploiting that DOI and accession articles never overlap in train. RegExperts (24th) post-filtered a long regex with corpus v4.1 and typed DOIs with Qwen2.5-32B-AWQ, separate prompts for body and references. Imdadul hasan hamim's team (40th) found corpus matching beat an LLM filter for DOIs.
- **Regex plus a trained classifier (20, 22 claimed, 94).** Kawsar Hossain (20th) used no lookup: DeBERTa filters, a QLoRA Qwen2.5-3B and Light-R1-14B-AWQ on labels from a GPT-5, Qwen3, Qwen2.5-72B and Llama-70B consensus, built a few hours a day after a 9-hour job. Muhammad Ibrahim's team (titled 22nd; the board's 22nd is STORM, so their rank is unverified) trained SciDeBERTa on Roderic Page's labels, then a filter that learned which corpus IDs the host labelled (719 of about 1,660), reaching 0.748 public. rai.two (94th) ran SciBERT with three labels, Primary, Secondary and Not_Labeled.
- **Regex plus a prompted LLM, no lookup (22, 27, 97, 124).** STORM (22nd) is the pure-ML ladder in section 6. NeoNa (27th) rebuilt PDF text by font size and used Qwen2.5-14B-AWQ for accessions, "much better than 32B for IDs". Skywill (97th) prompted Qwen2.5-32B-AWQ for Primary, Secondary or Literature; 72B, ensembling and fine-tuning did not help. Kirderf (124th) forced A/B answers from Qwen2.5-32B-AWQ, twice.
- **No writeup: 14 (Takashi Someya), 16 (Viktoria), 17 (wolf), 18 (hamlet), 19 (Ebi).** Methods unknown. 21st (M & K) posted [alternative approaches](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606764) rather than a writeup: an LLM check of GBIF species references and author cross-checks.

### The best contrasting entry

The sharpest contrast is inside 2nd place: the same lookup with five rules (0.739) and with MedGemma and BiomedBERT on top (0.786). Same candidates, same team, the models' entire contribution visible as one number, and the first submission was already gold.

## 9. What the forum taught everyone

![Public rank against private rank for the top 20: the three winners came from public 9th, 10th and 12th, while the public top six fell to private 4th, 6th, 7th, 11th, 12th and 15th](/imgs/blogs/kaggle-make-data-count-solutions-8.webp)

The decisive idea was published mid-competition. keakohv's comment describing the DOI lookup and the host's comment on label sources were the turning point; 5th place and a commenter on the 20th-place thread both say they rebuilt afterwards. Roderic Page's annotations (the 0.446 thread, 75 votes) made the label noise impossible to ignore, and Hzwlf's "My Rule-Based Method Beats My LLM Attempts" put numbers on the theme: an all-SAMN-Primary rule scored 0.660 against 0.600 for LLM classification.

Then the shake-up. Top-20 public scores ran from 0.76 to 0.92, private from 0.66 to 0.80. The winners came from public 9th, 10th and 12th; the public top six finished 4th, 6th, 7th, 11th, 12th and 15th. The writeups agree on why: family whitelists and accession rules tuned on a 30% public split of noisy, partially labelled data. Four teams (7th, 9th, 11th, 13th) left a better private submission unselected.

STORM (22nd) raised the fairness question: corpus lookup cannot work for new papers not yet in any corpus. Commenters replied that the host updates both sources continuously. Both are right, and that tension belongs in the lessons.

### After the competition: the host put the solutions into production

On 2026-10-15 Make Data Count and Digital Science [announced](https://makedatacount.org/read-our-blog/new-frontier-for-open-data-metrics/) an open, monthly, CC0 collection of article-to-dataset links with Primary and Secondary labels, built by running the winning approaches at scale. The [pipeline repo](https://github.com/digital-science/ds-make-data-count-pipeline-external) (MIT code) says which idea came from whom: corpus-join candidates from 1st and 5th, metadata-similarity DOI typing, constrained zero-shot LLM and family majority from 1st, `isSupplementTo` and earliest citer from 2nd, forced-Secondary reference families and the cascade from 4th, XML table-row context from 5th. Release 202611 holds 8,827,044 citations over 2,104,669 articles and 4,542,467 datasets, with 91.87% classified.

It is the best external test of this post's claims, with the caveat that the figures are the authors' own and partly LLM-judged:

- **The forced SAMN and EMDB to Primary rules were retired.** Adjudication showed that reuse of reference strains breaks them; repository evidence (submitters, date, linked paper) replaced them. The single most popular accession rule of the leaderboard did not survive contact with real data.
- **Competition F1 falls to the "mid-0.5s"** on the official labels, against 0.70 to 0.80 for the winners. They argue most of those false positives are real citations the machine-made labels missed, which is the thesis of section 3 seen from the other side. Where the pipeline does classify a labelled pair, it agrees 94.9% of the time and covers 64.4% of 452 pairs.
- **Absence of deposit wording is not evidence of reuse.** Their LLM tier was right 94% of the time when it said Primary and 56% when it said Secondary (63 hand labels), so only Primary verdicts are written. That is a caution for every default-Secondary rule above.
- **Line breaks matter at scale:** handling DOIs split as `10. 1594/...` recovered about 9% of otherwise missed candidate articles.

The host recap counts [1,581 participants and 38,970 submissions](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/607004). I found no host-released corrected labels, and no repo or talk from the other top-27 teams beyond those cited here.

## 10. What did not work

Aggregated across the writeups, with who reported it, why it failed here, and whether the failure generalises (fine-tuning, model size and dropping accessions are the contested items in section 5; per-team failures are in section 8):

- **Regex extraction without external data** (13th, 20th, 22nd). Extractors found real datasets the key never recorded, and each of those is a false positive. STORM measured it: 0.613 private for pure ML extraction, 0.647 with the corpus as a filter, against 0.70 for a model-free lookup. The most consistent negative result, and specific to a machine-made key; on a human-made key the extractor would win.
- **An LLM for DOI type** (1st), with metadata and snippet, or as a CatBoost reviewer. The model had to rediscover author overlap from text that a tree read exactly from registry fields. This failure transfers: when the deciding evidence is structured, a language model adds variance, not signal.
- **An LLM for accession type** (12th; 9th chose a rule). Snippets around accessions are often table cells or bare lists, and with labels this noisy the model fits noise. It worked for 1st and 8th only with smoothing or table context, so the failure is "LLM on a thin snippet", not "LLM".
- **Reasoning before the answer** (9th). He gives no reason; the likely one is that free-text reasoning gave the model room to argue itself into a label the text miner's key did not hold, and cost tokens in a 9-hour budget. Expected to help on a human-made key; did not here.
- **Chunked NER sweeps with a 32B model** (9th). A 2,048-token sweep improved neither CV nor LB; it finds more IDs, which is the wrong direction when recall beyond the miner is penalised. Same root cause as regex extraction.
- **Semantic or keyword search to build context** (9th), against 2nd place's BM25-against-abstract retrieval, which worked. The difference is the query: 2nd place searched with the dataset's own abstract, a sharp query; generic search returned generic paragraphs.
- **Publication date versus dataset creation date** (9th). Deposits are often created years before the paper and reused within months, so the date gap is noisy. The *citation-order* version (earliest citer is Primary; 2nd, 6th) and 12th's three-year BioSample rule did work, because they compare against other papers, not one date.
- **DataCite relation types and article-context features for DOIs** (1st). Already covered by author overlap; 2nd place's `isSupplementTo` rule survived as the one rule kept beside MedGemma, so the relation carries a little signal at the margin.
- **Fancier, Chinese, or metadata-enriched accession prompts** (1st; kept only for SAMN, where it scored 0.001 private below simply forcing SAMN to Primary). Prompt changes moved scores by less than the leaderboard noise; not worth submissions.
- **The Marker PDF parser** (1st and 9th). Better text, too slow for the notebook, and the lookup made text quality matter only for the "appears in text" check, which whitespace normalisation already solved.
- **Fixing DOI version suffixes, GPT-OSS labelling** (13th). 13th gives no reason; my guess is that the key recorded versions as the corpus had them, so "fixing" them broke exact matches. Teacher labels from another model had 4th's and 7th's problem of describing a reader, not the miner.
- **Choosing the final submission by public score** (7th, 9th, 11th and 13th). Each left a better private run unselected; 7th by 0.019, 13th by a gold medal. With noisy partial labels on a 30% split, local validation on fully labelled articles was the better selector, and that lesson transfers to every competition.

## 11. Lessons that transfer

1. **Find out how the labels were made, then use that process.** The winners used the label source as their candidate generator (1st, 2nd). A better extractor than the label source is, by the metric's definition, worse.
2. **Put the LLM where language decides the answer, nowhere else.** 1st typed accessions with Qwen because context mattered, and DOIs with CatBoost because ownership is metadata. The LLM on DOIs lost.
3. **Build the rule baseline first and make the model beat it.** 2nd place's rules alone were gold; 6th and 10th never needed an LLM; Hzwlf's rule beat his LLM by 0.06.
4. **When labels are scarce, the LLM can be the labeller.** The NVIDIA agent's warm-up labels were worth about +0.02; 7th distilled Gemini into small local models.
5. **Spend big-model compute only where the small model hesitates.** The cascade fit a 72B model into 9 hours by sending it 10% of the work.
6. **Never select on a 30% public split of noisy labels.** The public top six all fell.

### If you enter a competition like this

- Read every host comment on how labels were produced. If it is a database or a model, download it.
- Measure candidate recall and precision separately from the type decision.
- Write and submit the rule baseline before any model.
- Split the problem by what drives the answer (metadata versus text) and pick a model per half.
- A wrong type costs a FP and a FN: when unsure, leave the row out.
- Validate on fully labelled articles; pick finals by local validation, not public rank.

For the rest of this track, see [Santa 2024's perplexity puzzle](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2024-perplexity-puzzle-solutions), [Drawing with LLMs](/blog/machine-learning/learn-from-kaggle/kaggle-drawing-with-llms-solutions), [Jigsaw's agile community rules](/blog/machine-learning/learn-from-kaggle/kaggle-jigsaw-agile-community-rules-solutions) and [Deep Past's Akkadian translation](/blog/machine-learning/learn-from-kaggle/kaggle-deep-past-akkadian-translation-solutions). The closest cousin is [PII Data Detection](/blog/machine-learning/learn-from-kaggle/kaggle-pii-data-detection-solutions), another extraction task where the winning LLMs never ran at inference.

## References

Ranks and private F1 scores come from the final Kaggle leaderboard; methods and numbers come from each team's writeup, comments and published code or data, linked where used.

**Competition**

- [Overview](https://www.kaggle.com/competitions/make-data-count-finding-data-references)
- [All writeups](https://www.kaggle.com/competitions/make-data-count-finding-data-references/writeups)
- [Updated labels and metric](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/589314)
- [Data quality](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/584899)
- [Host on label sources](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/584337)
- [Roderic Page's labels](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/586075)
- [Train vs test labels](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/584792)
- [My rule-based method beats my LLM attempts](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/598550)
- [keakohv's DOI lookup comment](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/600330)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Ali / Kea | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606853) | [notebook](https://www.kaggle.com/code/keakohv/mdc-1st-place-solution-catboost-and-qwen) · [confusion matrices](https://www.kaggle.com/code/keakohv/type-confusion-matrices-for-mdc-1st-place-soluton) · [repo](https://github.com/KeaKohv/make-data-count-competition-additional-code) | [corpus](https://www.kaggle.com/datasets/keakohv/data-citation-corpus-v4-1-eupmc-and-datacite) · [accession map](https://www.kaggle.com/datasets/keakohv/eupmc-accession-ids-to-article-mapping) · [creators](https://www.kaggle.com/datasets/keakohv/datacite-datasets-creators-and-published-year) · [BioSample](https://www.kaggle.com/datasets/keakohv/biosample-accession-id-submitter-and-date) |
| 2nd | Mohsin and Nikhil | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606786) | [repo](https://github.com/mohsinkhn/kaggle-finding-data-references-solution) | [checkpoints](https://www.kaggle.com/datasets/nikhilmishradev/doi-rdm-page-v2) |
| 3rd | BRBR | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606879) | [notebook](https://www.kaggle.com/code/tomirol/mdc-final-sub) | [folds](https://www.kaggle.com/datasets/arc144/mdc-debertas-new) · [tables](https://www.kaggle.com/datasets/tomirol/mdcdatasetv3) |
| 4th | [NVIDIA] Raja & Ahmet & David | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606921) | [repo](https://github.com/rbiswasfc/mdc-4th-place-solution) · [pipeline](https://www.kaggle.com/code/conjuring92/mdc-a12-mdc-pipeline) · [agent demo](https://www.kaggle.com/code/conjuring92/mdc-tool-calling-agent-demo) | [synthetic data](https://www.kaggle.com/datasets/conjuring92/mdc-type-synthetic-v1) · [agent thread](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606752) |
| 5th | cm391 | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606769) | [CPU notebook](https://www.kaggle.com/code/mccocoful/mdc-cpu-submission) | [helpers](https://www.kaggle.com/datasets/mccocoful/my-whls) · [extractor](https://www.kaggle.com/datasets/mccocoful/mdc-code-v3) |
| 6th | Team | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606867) | [notebook](https://www.kaggle.com/code/conormacamhlaoibh/mdc-final-submissions) | [NER model](https://www.kaggle.com/models/conormacamhlaoibh/distilbert-ner) |
| 7th | 反卷局重新起航 | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606757) | none found | [LoRA adapters](https://www.kaggle.com/datasets/pingfan/mdc-14b-ids-lora) |
| 8th | zhang2dog | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606768) | none found | none found |
| 9th | flash attention | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606743) | [repo](https://github.com/bogoconic1/9th-place-kaggle-mdc-finding-data-references) · [notebook](https://www.kaggle.com/code/yeoyunsianggeremie/9-mdc-final-solution-notebook) | none found |
| 10th | Khoi Nguyen | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606740) | none found | none found |
| 11th | Have Hope | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606940) | none found | none found |
| 12th | choya & Okumura & takai | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606745) | none found | [review (ja)](https://zenn.dev/mkj/articles/0d42ec3db44749) · [announcement](https://matsuo-institute.com/2025/09/813/) |
| 13th | RB, NB, BD | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606979) | none found | none found |
| 14th | Takashi Someya | no writeup | none found | none found |
| 15th | idk | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606751) | none found | none found |
| 16th to 19th | Viktoria, wolf, hamlet, Ebi | no writeup | none found | none found |
| 20th | Kawsar Hossain | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606746) | none found | none found |
| 21st | M & K | [alternative approaches](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606764) | none found | none found |
| 22nd | STORM | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606794) | none found | none found |
| unverified | Muhammad Ibrahim's team | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606822) | none found | none found |
| 24th | RegExperts | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606851) | none found | none found |
| 27th | NeoNa | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606852) | none found | none found |
| 40th | Imdadul hasan hamim | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606923) | none found | none found |
| 94th | rai.two | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606811) | none found | none found |
| 97th | Skywill | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/606782) | none found | none found |
| 124th | Kirderf | [discussion](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/608826) | none found | none found |

**Code and earlier work**

- [Roderic Page's training labels](https://github.com/rdmpage/make-data-count-training-data)
- [Digital Science production pipeline](https://github.com/digital-science/ds-make-data-count-pipeline-external) and [announcement](https://makedatacount.org/read-our-blog/new-frontier-for-open-data-metrics/)
- [Host recap](https://www.kaggle.com/competitions/make-data-count-finding-data-references/discussion/607004)

**Related posts on this blog**

- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [Debugging gradient boosting and class imbalance](/blog/machine-learning/debugging-training/gradient-boosting-and-imbalance-debugging)
- [Constrained decoding from first principles](/blog/machine-learning/inference-engineering/constrained-decoding-from-first-principles-masking-logits-with-an-fsm)
- [Weight-only quantization with GPTQ and AWQ](/blog/machine-learning/edge-ai/llm-quantization-weight-only-gptq-awq)
- [Debugging LoRA and PEFT](/blog/machine-learning/debugging-training/debugging-lora-and-peft)
- [vLLM deep dive](/blog/machine-learning/inference-frameworks/vllm-deep-dive)
- [Santa 2024's perplexity puzzle](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2024-perplexity-puzzle-solutions)
- [Drawing with LLMs](/blog/machine-learning/learn-from-kaggle/kaggle-drawing-with-llms-solutions)
- [Jigsaw's agile community rules](/blog/machine-learning/learn-from-kaggle/kaggle-jigsaw-agile-community-rules-solutions)
- [Deep Past's Akkadian translation](/blog/machine-learning/learn-from-kaggle/kaggle-deep-past-akkadian-translation-solutions)
- [PII Data Detection](/blog/machine-learning/learn-from-kaggle/kaggle-pii-data-detection-solutions)
