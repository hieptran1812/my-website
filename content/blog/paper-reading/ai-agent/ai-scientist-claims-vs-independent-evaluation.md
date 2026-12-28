---
title: "Sakana's AI Scientist: Claims Set Beside an Independent Evaluation"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "What Sakana claimed for The AI Scientist, what Beel and colleagues found when they ran it, and which system version each result actually describes."
tags: ["paper-reading", "agent", "ai-agent", "ai-scientist", "automated-research", "evaluation", "peer-review", "llm-evaluation", "reproducibility"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Towards End-to-End Automation of AI Research / Evaluating Sakana's AI Scientist: Bold Claims, Mixed Results, and a Promising Future?"
  authors: "Sakana AI, Oxford and UBC authors; Joeran Beel, Min-Yen Kan and Moritz Baumgart"
  venue: "Nature 651, 914-919 (2026), peer reviewed; SIGIR Forum 59(1) (2025), unrefereed by default"
  url: "https://arxiv.org/abs/2606.15497"
---

> [!tldr]
> - **Claim.** The AI Scientist runs the whole research loop, from idea to manuscript to review, and one of its papers passed the first round of peer review at an ICLR 2025 workshop.
> - **Independent test.** Beel, Kan and Baumgart ran the first, template-based version and saw 5 of 12 experiments fail, weak novelty checks and unreliable numbers in manuscripts.
> - **The catch.** The workshop paper came from a different, later, template-free version that Beel did not test.
> - **Surprise.** Sakana's own first-version tables show failure rates in the same range as Beel's 42%.
> - **Where it is weak.** The independent test is small (one domain, one model), and the headline peer-review result is one paper out of three hand-selected submissions.

"An AI wrote a paper that passed peer review" and "an independent group found the AI Scientist fails at basic experiments" are both accurate statements. They are also about different software.

This post lines up each claim with the evidence that bears on it, and marks which version that evidence touched. Related agent-for-science work is covered in the [Kosmos](/blog/paper-reading/ai-agent/kosmos-an-ai-scientist-for-autonomous-discovery) and [shadow evaluation](/blog/paper-reading/ai-agent/shadow-evaluation-ai-research) posts.

## The documents and their status

| Document | Version of the system | Status |
| --- | --- | --- |
| [The AI Scientist](https://arxiv.org/abs/2408.06292), August 2024 | v1, template-based | Preprint, not peer reviewed |
| [Beel, Kan, Baumgart](https://arxiv.org/abs/2502.14297), arXiv February 2025 | v1 code | SIGIR Forum 59(1), June 2025 |
| [The AI Scientist-v2](https://arxiv.org/abs/2504.08066), April 2025 | v2, template-free | Preprint, not peer reviewed |
| [Towards End-to-End Automation of AI Research](https://www.nature.com/articles/s41586-026-10265-5), March 2026 | Both, as two modes | Nature, peer reviewed |
| [Sakana's announcement](https://sakana.ai/ai-scientist-nature/), 26 March 2026 | Summary of the above | Company post, not peer reviewed |

The Nature publication checks out in the publisher's Crossref record: received 8 July 2025, accepted 11 February 2026, online 25 March 2026. One reading caveat: the journal page was unavailable when I wrote this, so Nature quotes below come from the authors' own [arXiv copy](https://arxiv.org/abs/2606.15497) dated 31 March 2026, which may differ from the typeset article.

The independent paper needs a caveat too. SIGIR Forum is a community newsletter whose contributions are described as unrefereed unless otherwise indicated, so it is best read as a careful independent report and not as a peer-reviewed study. I read arXiv version 3, whose title differs from the Forum title.

![Lane diagram of the two AI Scientist versions over time, showing that the Beel test covers only the template-based lane](/imgs/blogs/ai-scientist-claims-vs-independent-evaluation-1.webp)

## What the system is, in two shapes

Research is a loop: pick a question, check it is new, write code, run it, write it up, get criticised. The claim is that one pipeline can do all of it with no person in the middle.

### Template-based mode (v1)

A person supplies a small, working training script (the template), a prompt and a seed idea or two. The model then grows an archive of ideas, checks each against the Semantic Scholar search API, and hands the chosen ones to Aider, an LLM coding assistant that edits the script. Experiments run one after another. The model writes a LaTeX paper from its notes, and a second LLM scores it.

![Figure 1 of the AI Scientist v1 preprint (Lu et al., 2024): idea generation, experiment iteration and paper write-up](/imgs/blogs/ai-scientist-claims-vs-independent-evaluation-fig1.webp)

### Template-free mode (v2)

The template is gone. The model writes its own starting code and searches over a tree of attempts. Each node is one script plus its run log. A node that crashes, or whose plots a vision model rejects, is marked buggy and may be debugged in a child node; a clean node may be refined. The search passes through four stages: initial investigation, hyperparameter tuning, the research agenda and ablations.

The Nature description uses OpenAI o3 for ideas and code critique, Claude Sonnet 4 for code, GPT-4o for vision tasks and o4-mini for review, with a 15-hour ceiling per paper.

![Figure 1 of the Nature paper, arXiv copy (Yamada et al., 2026): workflow, review scores by model release date, and reviewer accuracy](/imgs/blogs/ai-scientist-claims-vs-independent-evaluation-fig2.webp)

## What the independent evaluation did

Beel's team gave the v1 code a task of its own: improve the energy efficiency of FunkSVD, a classic matrix-factorization recommender, on MovieLens-100k. The model was `gpt-4o-2024-05-13`. A third-year bachelor's student did the setup and coding, about 5 hours of installation and 15 hours on the template.

The system generated 10 ideas, and with 2 seed ideas that made 12 experiments. Seven ran and produced manuscripts. Total API spend was USD 42, or USD 6 per manuscript, plus 25 hours of human effort excluding installation, about 3.5 hours each.

So Sakana's cost claim of roughly USD 15 per paper survives, and Beel says it "seems realistic". What that price leaves out is the human time to prepare the template.

The paper's Table 1 shows how much the code actually changed.

![Table 1 of Beel et al.: net characters added to the experiment script at each of five coding iterations](/imgs/blogs/ai-scientist-claims-vs-independent-evaluation-fig3.webp)

Here the paper disagrees with itself. The abstract says each iteration added "only 8% more characters on average". The body says 529 characters, about 8%, in the **first** iteration, followed by 118, 83, 66 and 21. Averaging those five against the 6,260-character baseline gives

$$
\bar{\Delta} = \frac{529 + 118 + 83 + 66 + 21}{5} = 163.4 \text{ characters} \approx 2.6\% \text{ of } 6260
$$

where $\bar{\Delta}$ is the mean net change per iteration. The conclusion (small edits) gets stronger, but the abstract's number is wrong.

![Bar chart of characters added per coding iteration, with the first iteration at 8.5 percent and the five-iteration mean at 2.6 percent](/imgs/blogs/ai-scientist-claims-vs-independent-evaluation-5.webp)

## Claim 1: it can execute its own experiments

Beel's result is that 5 of 12 experiments failed on coding errors:

$$
f = \frac{N_{\text{failed}}}{N_{\text{ideas}}} = \frac{5}{12} \approx 42\%
$$

That sounds damning until you compare it with the v1 preprint's own results tables. There, three templates report how many ideas were judged novel and how many of those passed experiments. Pooling the three templates (my arithmetic, using novel ideas as the denominator), GPT-4o passed 69 of 136, so 49% did not. Claude Sonnet 3.5 passed 83 of 146 (43% did not), DeepSeek Coder 93 of 125 (26%), and Llama 3.1 405B 72 of 108 (33%).

![Bar chart comparing the Beel failure rate with failure rates computed from the v1 preprint tables](/imgs/blogs/ai-scientist-claims-vs-independent-evaluation-2.webp)

The tasks differ, so this is not a controlled comparison. It does show that the 42% is not an outlier from one unlucky setup: the authors' own GPT-4o runs were no better. The Nature text also says the template-based version fails to execute a significant fraction of its ideas.

Running is not the same as being right. In Beel's e-fold cross-validation run (a scheme that stops early instead of always using $k$ folds), the system meant to test four values of $e$ but kept it fixed at 2, and did not re-run the baseline. The v1 preprint had warned of this class of error, and said one should check the implementation by hand before trusting results.

## Claim 2: it finds novel ideas

The novelty check works like this. The model writes search queries, reads up to 10 Semantic Scholar results per query, and may iterate up to 10 times. If nothing clearly matches, the idea is marked novel.

Beel saw all 10 generated ideas and both seeds marked novel, including micro-batching for stochastic gradient descent, which is long established. Their footnote adds that earlier test runs did sometimes flag ideas as non-novel. The v1 tables point the same way: in one template GPT-4o kept 51 of 51 ideas as novel.

The weakness is structural. "My search found no match" and "no match exists" are different statements, and a check that defaults to novel turns every retrieval miss into a discovery. Version scope: this was observed on v1. The Nature pipeline still filters ideas through literature search, and I found no independent novelty audit of the v2 mode in the documents read here.

## Claim 3: the manuscripts are sound

Across Beel's 7 manuscripts, the median was 5 references (range 2 to 9), and only 5 of 34 references were from 2020 or later. Four of 7 had missing figures, repeated sections or placeholders such as "Conclusions Here". Four of 7 reported incorrect or hallucinated numbers.

The v1 preprint concedes the same failure types: trouble finding relevant citations, invented hardware details, and an early prompt that produced a whole fabricated ablation table. It advised against taking that version's scientific content at face value.

Beel still calls the level of automation remarkable.

## Claim 4: the automated reviewer matches humans

The reviewer is also the instrument for the scaling results, so this claim carries extra weight.

### The metric, from intuition up

A reviewer says accept or reject, and we compare with what the conference decided. Plain accuracy misleads when most papers are rejected, since rejecting everything scores well. Balanced accuracy averages the hit rate on each class:

$$
\text{BA} = \frac{1}{2}\Big(\underbrace{(1 - \text{FNR})}_{\text{accepted papers caught}} + \underbrace{(1 - \text{FPR})}_{\text{rejected papers caught}}\Big)
$$

where FNR is the share of accepted papers the reviewer rejects, and FPR is the share of rejected papers it accepts. As a tiny example, a reviewer with FNR 0.17 and FPR 0.45 gets $\frac{1}{2}(0.83 + 0.55) = 0.69$.

### What the two reviewers report

The v1 reviewer (GPT-4o, on 500 ICLR 2022 papers) reported 65% balanced accuracy against a human 66%, after thresholding its score at 6. The Nature reviewer (o4-mini, five reviews plus a meta-review) reports 69% on 2017 to 2024 papers and 66% on 2025 papers. The human reference is derived from the NeurIPS 2021 experiment in which two committees judged the same submissions.

![Grouped bars comparing the automated reviewer with the human committee baseline on balanced accuracy, accuracy and both error rates](/imgs/blogs/ai-scientist-claims-vs-independent-evaluation-3.webp)

On the Nature paper's 2017 to 2024 set, the automated reviewer's false positive rate is 0.45 against 0.17 for humans: it accepts nearly half of the papers the conference rejected. Its plain accuracy is 0.65, which equals the "always reject" row in the same table. Yet the supplement says the reviewer achieves a comparable "F1 score, accuracy, AUC, and false positive rate" to human agreement. The false positive part of that sentence contradicts the table.

Two smaller problems. The supplement's ablation table gives the final five-review ensemble 0.77 balanced accuracy, 0.69 accuracy and FPR 0.42, which does not match the headline table (0.69, 0.65, 0.45), and I found no explanation. And the human and model numbers come from different paper sets with different accept shares, which the authors acknowledge as a distribution shift. On the human set, my own calculation from their counts is that 558 of 764 papers were rejects:

$$
\text{Accuracy}_{\text{always reject}} = \frac{558}{764} \approx 0.73
$$

That equals the human accuracy, so plain accuracy does not separate careful reviewing from blanket rejection there.

### What Beel saw

Beel ran the v1 reviewer on 10 human papers from OpenReview, 5 accepted and 5 rejected. It rejected 9. The text says this included four accepted papers, and that the single paper it accepted had been rejected by humans. Those cannot both hold: if the only accept was a human reject, the 9 rejections contain all 5 accepted papers. The same sentence appears in all three arXiv versions. Either way, at least four of five accepted papers were turned down.

That is not necessarily at odds with Sakana. The v1 preprint's uncalibrated GPT-4o (one-shot) reviewer had FNR 0.76. The 65% figure needed a threshold on the scores, and Beel describes reading the reviewer's binary decision, with no mention of a threshold. That explanation is my inference.

On the 7 AI-written manuscripts, the reviewer recommended rejecting all of them, but missed the placeholder text, formatting errors and flawed results. Right verdict, incomplete reasons.

## Claim 5: a paper passed peer review

This is the v2 claim, and Beel cannot speak to it: their study predates the v2 preprint.

The facts, from the Nature and v2 papers. Three manuscripts were submitted to the "I Can't Believe It's Not Better" workshop at ICLR 2025, with organiser consent and university ethics approval. Reviewers knew some submissions might be AI-written. One paper scored 6, 7 and 6 (mean 6.33), in roughly the top 45%. It was withdrawn by prior agreement, so it was never published. The other two were not accepted.

The authors state the limits themselves. The workshop accepts about 70% of submissions, against 32% for the ICLR 2025 main conference. Their internal review concluded that none of the three met the main-conference bar.

"Without any human modification" refers to the text, but people did choose. The supplement's statistics table lists 24, 7 and 6 write-ups behind the three topics, and humans picked one of each.

![Grid of cells showing 37 write-ups reduced by human selection to 3 submissions and 1 acceptance](/imgs/blogs/ai-scientist-claims-vs-independent-evaluation-4.webp)

So the result is 1 accept from 3 submissions, drawn from 37 write-ups. The v2 authors say plainly that the goal was to see whether the system could produce at least one passing paper, not what fraction would pass. The two accounts of the funnel also differ: the v2 preprint describes about twenty ideas in each of two batches, while the Nature supplement lists 25 core ideas and 136 applied ones.

Two more details matter. The authors' code review of the accepted paper found that about **57% of the test set overlapped with the training set**, because examples were sampled without a duplicate check. The paper also misattributed the LSTM to a textbook instead of Hochreiter and Schmidhuber, and the v2 authors noted that one of its figures contradicted its claims about an attention model. And the automated reviewer, on its default conference prompt, rated all three submissions below the bar; only after the prompt was recalibrated for a workshop did it pass the one the humans passed.

## The claims side by side

| Claim | Version | Independent evidence | Where it stands |
| --- | --- | --- | --- |
| About USD 15 per paper | v1 | Beel: USD 6, plus human setup | Holds for API cost |
| Executes experiments | v1 | Beel: 5 of 12 failed | Weak, consistent with v1 tables |
| Checks novelty | v1 | Beel: all 12 marked novel | Not supported |
| Near-human reviewer | v1 | Beel: at least 4 of 5 accepts rejected | Depends on calibration |
| Reviewer at 69% balanced accuracy | Nature | None seen | Self-reported, high FPR |
| Passed peer review | v2 | None seen | True for one workshop paper |
| Quality rises with better models | Nature | None seen | Scored by the same reviewer |

"None seen" means none in the sources read here.

The last row is the one I would treat with most care. The Nature paper reports that scores rise with model release date and with more search nodes, with $p < 0.00001$ for the release-date correlation. Those scores come from the automated reviewer. A judge that accepts 45% of rejects, and might favour what newer models write, could produce an upward line without the research getting better at the same rate. That is a risk to test, not something shown.

## Critique

**What is strong.** The Nature paper states its main limits openly: one of three accepted, a low workshop bar, hallucinations, errors in implementation. The pre-agreed withdrawal and ethics approval are a good template for this kind of experiment. Beel published their reproduction code and reported the cost claim in Sakana's favour.

**What is weak on the independent side.** One dataset, one domain, one template and fixed seed ideas, all of which the authors list as limits, plus a single model and a student operator. The percentages rest on denominators of 7 to 12. The work tests a v1 release with a 2024 model, so it says little about tree search with 2025 models. The arithmetic slips above (8%, and the reviewer counts) persisted into version 3.

**What is weak on the Sakana side.** In the documents read here there is no submission-level success rate over unselected outputs, no baseline such as a plain coding agent given the same compute and topic, and no blind comparison of human-selected against system-selected write-ups. I also found no mention of the Beel evaluation in the Nature arXiv copy or its Crossref reference list, although it appeared before the July 2025 submission.

**What would change my mind.** A preregistered run of the template-free system on topics chosen by outsiders, submitting every write-up it produces (or a random sample) to blind review, with code audits for leakage. If accepts held up at a rate comparable to human submissions to the same venue, and the code survived the audit, I would treat "it does research" as shown and not only "it can produce a passing paper". The same logic as in [matched-budget tests of self-improvement](/blog/paper-reading/ai-agent/self-improvement-claims-matched-budget) applies: compare against something simple at equal cost.

## What to take into practice

Label the version, count how many outputs were generated for each one shown, read error rates before using an LLM reviewer as a gate, and audit the code. Agents that game their own tests are a related risk, covered in the [ImpossibleBench post](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation).

## References

- Yamada, Lange, Lu, Lu, Hu, Foerster, Ha, Clune. Towards End-to-End Automation of AI Research. Nature 651, 914-919 (2026). [DOI](https://doi.org/10.1038/s41586-026-10265-5), [arXiv copy](https://arxiv.org/abs/2606.15497)
- Beel, Kan, Baumgart. Evaluating Sakana's AI Scientist. SIGIR Forum 59(1), 2025. [DOI](https://doi.org/10.1145/3769733.3769747), [arXiv](https://arxiv.org/abs/2502.14297)
- Lu et al. The AI Scientist. [arXiv 2408.06292](https://arxiv.org/abs/2408.06292)
- Yamada et al. The AI Scientist-v2. [arXiv 2504.08066](https://arxiv.org/abs/2504.08066)
- Code: [v1](https://github.com/SakanaAI/AI-Scientist), [v2](https://github.com/SakanaAI/AI-Scientist-v2), [Beel reproduction](https://code.isg.beel.org/ISG-Siegen/the-ai-scientist-reproduced)
- Sakana AI. [The AI Scientist in Nature](https://sakana.ai/ai-scientist-nature/) (company post)
