---
title: "BigQuery AI Hackathon on Kaggle: what all 11 winners built with LLM functions inside SQL"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "Google's 100,000 USD BigQuery AI hackathon asked 276 teams to solve a business problem with Gemini, embeddings and multimodal tables called straight from SQL. A walk through the weighted rubric, the functions the winners used, a feature matrix across all 11 awarded entries, and why breadth beat measured accuracy."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "hackathon", "bigquery", "vector-search", "rag", "gemini", "multimodal", "sql"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 49
---

> **TL;DR.** BigQuery AI: Building the Future of Data (Kaggle, 12 August to 22 September 2025) paid 100,000 USD for projects that solve a real business problem with large language models called from inside SQL. Three categories (Generative AI, Vector Search, Multimodal) each paid 15k, 9k and 6k USD, plus two 5k Honorable Mentions: 11 awarded entries out of 276 teams. **Nobody fine-tuned anything**: all 11 used hosted Gemini or an embedding model through BigQuery, and the edge was **breadth of the sponsor's toolbox wired to one believable user**, with a dollar number attached. The three 1st places are the broadest builds and report no quality metric; the two most rigorous evaluations finished 2nd. Reading the published code of the entries we could check also shows that several headline numbers do not mean what the writeup says (section 11). **The one lesson:** in a sponsor hackathon the rubric is the leaderboard, and 30 of its 110 points need no model at all.

![The hackathon on one card: 41 days, 276 teams, three categories with their SQL functions, and a 100,000 USD pool drawn as coin stacks to scale](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-1.webp)

The card above is the whole contest. There is no hidden test set and no score: a panel read every submission, re-ran every winner, and paid for the project that best showed a data warehouse with Gemini living inside it. The host awarded exactly 11 entries and published no rubric scores, so this post covers **every prize winner** in depth and invents nothing beyond them. **273 writeups found on the writeups tab, all covered**: the 11 winners each get their own section and figure, and the other 262 are grouped by theme with counts in section 10. Every row count, hour saved, ROI and recall figure below is **the team's own claim** from its writeup unless marked as the host's.

Siblings: the [gpt-oss red-teaming post](/blog/machine-learning/learn-from-kaggle/kaggle-gpt-oss-red-teaming-challenge-findings), the [Gemma impact hackathons](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-impact-hackathons-winners), [OpenAI to Z](/blog/machine-learning/learn-from-kaggle/kaggle-openai-to-z-challenge-winners), the [Tunix hack](/blog/machine-learning/learn-from-kaggle/kaggle-tunix-hack-reasoning-winners), the [early Gemma and Gemini hackathons](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-gemini-early-hackathons-winners) and [Measuring AGI](/blog/machine-learning/learn-from-kaggle/kaggle-measuring-agi-cognitive-abilities-winners).

## 1. The brief in 60 seconds

As a friend would put it: "Google wanted proof that you can run a real AI product without leaving the warehouse. Pick a business problem, write SQL that calls Gemini, show it saves money, and publish everything so they can run it."

Formally, from the Overview and Evaluation pages and the host's winners thread:

| Item | Value |
| --- | --- |
| Dates | 2025-08-12 to 2025-09-22, deadline 23:59 UTC (41 days) |
| Hard rule | Use at least one of three approaches: Generative AI, Vector Search, Multimodal |
| Generative AI | `AI.GENERATE`, `AI.GENERATE_BOOL`, `AI.GENERATE_TABLE` and friends, `ML.GENERATE_TEXT` |
| Vector Search | `ML.GENERATE_EMBEDDING`, `VECTOR_SEARCH`, optionally a vector index |
| Multimodal | Object Tables over files in Cloud Storage, `ObjectRef` columns |
| Deliverable | A Kaggle writeup plus public code, and ideally a blog or video, an architecture diagram and a friction-feedback survey |
| Entrants | 276 teams, 276 submissions, 344 competitors |
| Prizes | 3 categories x (15,000 + 9,000 + 6,000 USD) + 2 Honorable Mentions x 5,000 USD |

The prize arithmetic checks out (3 x 30,000 + 2 x 5,000 = 100,000 USD), and 11 awards from 276 teams is a 4.0% hit rate. There is no notebook budget: compute was whatever your cloud project paid for, and the binding constraint was that the judges had to be able to run it.

## 2. The judging rubric, with weights

![The rubric drawn to scale: a 110-point bar split into ten sub-criteria, coloured by whether a line needs a working system, a story with a number, or only an artifact](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-2.webp)

This rubric publishes weights, with explicit 0, 5, 10 and 15 anchors per line. Notice how much of the bar is not about the model.

| Block | Sub-criterion | Points |
| --- | --- | --- |
| Technical implementation (35) | Clean, working code | 20 |
| | Core use of BigQuery AI | 15 |
| Innovation and creativity (25) | Novelty | 10 |
| | Impact on a metric (hours saved, revenue) | 15 |
| Demo and presentation (20) | Clarity of problem and solution | 10 |
| | Explanation plus architecture diagram | 10 |
| Assets (20) | Public blog or video | 10 |
| | Public GitHub repository | 10 |
| Bonus (10) | Feedback on BigQuery AI friction points | 5 |
| | Completed survey | 5 |

The base is 100 and the bonus takes the ceiling to 110:

$$
\underbrace{35}_{\text{technical}} + \underbrace{25}_{\text{innovation}} + \underbrace{20}_{\text{demo}} + \underbrace{20}_{\text{assets}} + \underbrace{10}_{\text{bonus}} = 110
$$

Group the lines by what earns them and three piles appear. **A working system** earns 35 (clean code 20, core BigQuery AI use 15). **A story with a number** earns 45 (novelty 10, metric impact 15, clarity 10, explanation and diagram 10). **An artifact or a form** earns 30 (blog or video 10, GitHub 10, friction feedback 5, survey 5). That last pile is 30 of 110 points, 27%, and none of it depends on how good your model is. The host said as much in the winners thread: "many of the non-winning submissions were missing multiple artifacts".

### How the judges actually judged

The host's announcement ([612730](https://www.kaggle.com/competitions/bigquery-ai-hackathon/discussion/612730)) describes the process, and it is stricter than most hackathons:

- **Every submission was read by a human**, some several times, and vetted by more than one judge.
- **Submissions missing artifacts were filtered** after checking, as was anything without BigQuery AI and anything not publicly accessible.
- **Every winning submission was replicated by the judges**, "sometimes making fixes or making the necessary DDL". Entries with "too many glaring holes" were passed over.
- Some strong entries were **dropped over responsible-AI concerns**, and replication took long enough that a separate thread announced a judging delay ([610964](https://www.kaggle.com/competitions/bigquery-ai-hackathon/discussion/610964)).
- Two unpaid "Commendable Noteworthy Submissions" (QualityNexus, Semantic Song Finder) took no prize; section 10 places them in the long tail.

Replication turns "clean, working code" from a style point into a gate: if a judge cannot rebuild your tables, the other 90 points never get counted.

## 3. BigQuery AI in five SQL shapes

Every winner combines a handful of these five SQL shapes. The snippets are **illustrative toys** with invented names, **not run against BigQuery**, following Google's documentation at contest time; never any team's code.

![Toy rows invented for illustration, modeled on TriLink's follow-up workflow: a calls table where each SQL function appends one new column per row](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-3.webp)

**Shape 1, a yes/no question per row.** `AI.GENERATE_BOOL` sends one prompt per row and returns a boolean, which is exactly what a triage `WHERE` clause wants. TriLink used it to flag calls that need a follow-up; CLARIS used it to raise insurance alerts.

```sql
-- Illustrative toy, not run against BigQuery. Table and connection names invented.
SELECT
  call_id,
  AI.GENERATE_BOOL(
    ('Does this customer need a follow-up call? Transcript: ', transcript),
    connection_id => 'us.gemini_conn',
    endpoint => 'gemini-2.5-flash'
  ).result AS needs_followup
FROM support.calls
WHERE call_date = DATE_SUB(CURRENT_DATE(), INTERVAL 1 DAY);
```

**Shape 2, structured extraction.** `AI.GENERATE_TABLE` takes a prompt per row and an output schema and returns typed columns: patent knowledge graphs, 50-field financial extractions, wildfire incident tables.

```sql
-- Illustrative toy, not run against BigQuery.
SELECT *
FROM AI.GENERATE_TABLE(
  MODEL `demo_project.support.gemini_flash`,
  (SELECT ticket_id,
          CONCAT('Classify this support ticket: ', description) AS prompt
   FROM support.tickets),
  STRUCT('device STRING, urgency STRING, need_on_site_visit BOOL' AS output_schema)
);
```

**Shape 3, embed then search.** `ML.GENERATE_EMBEDDING` writes a vector column; `VECTOR_SEARCH` joins a query table to a base table by distance. This pair is the core of retrieval-augmented generation done in SQL, the same pattern the [RAG system design post](/blog/machine-learning/large-language-model/how-to-build-effective-rag-system) builds in Python.

```sql
-- Illustrative toy, not run against BigQuery.
CREATE OR REPLACE TABLE kb.solution_emb AS
SELECT *
FROM ML.GENERATE_EMBEDDING(
  MODEL `demo_project.kb.text_embedder`,
  (SELECT solution_id, solution_text AS content FROM kb.solutions),
  STRUCT('RETRIEVAL_DOCUMENT' AS task_type)
);

SELECT query.call_id, base.solution_id, distance
FROM VECTOR_SEARCH(
  TABLE kb.solution_emb, 'ml_generate_embedding_result',
  (SELECT call_id, ml_generate_embedding_result FROM support.call_emb),
  top_k => 3, distance_type => 'COSINE'
);
```

**Shape 4, files as rows.** An Object Table is an external table whose rows are files in Cloud Storage (PDFs, audio, images). Combined with a multimodal Gemini call, a folder of 400 patent PDFs becomes a table you can `SELECT` from.

```sql
-- Illustrative toy, not run against BigQuery.
CREATE EXTERNAL TABLE docs.patent_pdfs
WITH CONNECTION `us.gemini_conn`
OPTIONS (object_metadata = 'SIMPLE', uris = ['gs://demo-bucket/patents/*.pdf']);
```

**Shape 5, the rest of the warehouse.** XGBoost with `ML.EXPLAIN_PREDICT`, K-Means, `AI.FORECAST` (TimesFM), `ML.TRANSCRIBE` for speech, `ML.PROCESS_DOCUMENT` for layout parsing, and BigFrames, a pandas-like Python API over all of it.

## 4. What made it hard

Three things, none of them a modelling problem. **Replication by strangers:** a private bucket or an undocumented setup step is a project the panel cannot score, so TriLink shipped all its datasets in the repository ("You won't have to re-run any simulation process for creating dataset"), plus three setup notebooks. **No data:** enterprise data is private, so winners built synthetic data (TriLink's telco), collected public documents (wildfire reports, 10-K filings, ESG PDFs) or used a BigQuery public dataset (Google Patents, Open Targets, NOAA storms, Labeled Patents). **Impact without users:** most winners answered the 15-point metric line with a back-of-envelope ROI model.

## 5. The winners table: all 11

The host announced places within each category. The order below follows the host thread.

| Category, place (USD) | Team | Project | What it is, in one line | Source |
| --- | --- | --- | --- | --- |
| Generative AI 1st (15k) | David Babu | TriLink | A synthetic telco with five SQL-native workflows and an agent on top | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/trilink-architecting-the-ai-native-digital-service) |
| Generative AI 2nd (9k) | Veysel Serifoglu | The AI Patent Analyst | Patent PDFs to a component knowledge graph to semantic search | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/the-ai-patent-analyst) |
| Generative AI 3rd (6k) | intellitrend | ESG and Financial Reports Insights Agent | Annual and ESG PDFs to a 50-field table and 5-year forecasts | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/new-writeup-1757758945521) |
| Vector Search 1st (15k) | SpeakAura.AI | SpeakAura AI | Speech therapy for stammering: transcribe, score, find similar sessions | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/ai-powered-speech-therapy-for-stammering-speakaura) |
| Vector Search 2nd (9k) | ReDrugAI | ReDrugAI | Drug repurposing by mechanism-of-action similarity on Open Targets | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/redrugai0421) |
| Vector Search 3rd (6k) | laoyu84 | Causal RAG | 10-K "why" questions answered by generated code over a causal graph | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/causal-rag) |
| Multimodal 1st (15k) | MASHUP | OncOmix AI | Multi-omics for 500 breast-cancer patients joined to PubMed retrieval | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/oncomix-ai) |
| Multimodal 2nd (9k) | seyyedreza madani | Grid Incident RAG | 153 wildfire incident reports to RAG plus extracted incident tables | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/grid-incident-rag) |
| Multimodal 3rd (6k) | Illya Moskvin, Jacob Bridges | Auto-Updating Documentation | Slack, Zoom and change requests folded into living docs | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/auto-updating-documentation) |
| Honorable Mention (5k) | sl02 | Patent Intelligence | Semantic search over 2.9M patents with explainable matches | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/patent-intelligence-semantic-search-for-innovation) |
| Honorable Mention (5k) | Tiyab K. | CLARIS | County-level storm risk narratives and alerts for insurers | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/county-level-augmented-risk-intelligence-system-cl) |

One curiosity: Auto-Updating Documentation opens its writeup by targeting the Generative AI track, and the judges placed it 3rd in Multimodal. The panel assigned categories itself.

## 6. The landscape: a feature matrix across all 11

![Feature matrix: the 11 winners as columns grouped by category, 13 features as rows, filled, empty or unknown cells, and an N of 11 count per row](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-4.webp)

Cells come from each team's writeup (or its linked notebook where the writeup was thin); a question mark means it does not say. Recounted from the cells: **0 of 11 fine-tuned a model**; every winner called hosted Gemini or an embedding model through BigQuery, except Patent Intelligence, which embedded offline with a small open model. **9 of 11** made a generation call (ReDrugAI unclear) and **9 of 11** used `VECTOR_SEARCH`, including 4 of the 6 Generative AI and Multimodal placings. **5 of 11** used `AI.GENERATE_TABLE`, **6 of 11** ingested files through Object Tables or `ObjectRef` (PDFs in four), and only **2 of 11** each used BigFrames, `AI.FORECAST` or a tool-using agent. All 11 published code, 7 a video, 4 a live demo; when we rechecked on 2026-12-25, the SpeakAura and Patent Intelligence repositories returned 404 and the SpeakAura app was down. Just **4 of 11** report any quantitative quality measure, and two compare against a baseline. Section 11 checks what several of those claims rest on.

### Table stakes

Nearly every winner shared four things: a public repo plus an architecture diagram (the asset and explanation lines); a quantified business impact, which nearly every judges' note mentions; a pipeline kept **inside BigQuery SQL** rather than calling Gemini from Python; and three or more functions crossing category lines, so a "Vector Search" winner usually also generates text.

### What separated the 1st places

![Evaluation evidence against placement: each winner as a dot, rows for 1st, 2nd, 3rd and Honorable Mention, columns from nothing measured to a quantitative comparison against a baseline](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-5.webp)

The three category winners are the **broadest builds**: TriLink wires five workflows, six or more functions, a BigQuery ML model and an agent; SpeakAura chains seven functions behind an app; OncOmix claims all three approaches. And none of the three reports a quality metric. The two most rigorous evaluations, ReDrugAI's leave-one-out recall and Grid Incident RAG's 358-question judged test, both finished 2nd. Causal RAG, which compared against two baselines, finished 3rd.

That is what the rubric says: "impact on a metric" means hours saved, not recall, and breadth scores on core use and novelty at once.

### Where the winners contradict each other

- **Native versus external embeddings.** Most used `ML.GENERATE_EMBEDDING`; Patent Intelligence found it too slow at 2.9M rows (section 9). Everyone else embedded thousands of rows, not millions.
- **Free prompts versus schemas.** TriLink deliberately used plain `AI.GENERATE` over `AI.GENERATE_TABLE` for coaching, because "the current structure gave us more control on the prompt design"; the Patent Analyst and ESG built their core on `AI.GENERATE_TABLE` schemas.
- **Model size.** Causal RAG argues Gemini 2.5 Flash with code generation matches 2.5 Pro and is more stable; ESG chose 2.5 Pro for extraction.

## 7. The 1st places in depth

### TriLink (Generative AI 1st, David Babu)

![TriLink as five lanes off one warehouse: follow-up, coaching, churn, ticket triage and an ADK agent, each a short chain of BigQuery AI functions](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-6.webp)

**Problem.** Call-centre agents, managers and field technicians whose useful data (transcripts, tickets, device photos) is unstructured; the warehouse as the "central nervous system" of an AI-native company.

**What was published.** This is the richest package of the 11: an MIT-licensed [repository](https://github.com/hazardscarn/TriLink/tree/main) with four notebooks, the simulators, about 63 MB of CSV, 98 ticket images and a connection setup guide. The [actions notebook](https://github.com/hazardscarn/TriLink/blob/5fbf7fd436231f3e211fcd958702bff9e67b9cc8/trilink_notebooks/bigquery_actions.ipynb) keeps its stored outputs, so this section can check the writeup against what the queries returned.

**Data.** Entirely synthetic: a fictional Ontario telco with 100,000 customers, 2,500 base calls and 350 September calls. Gemini 2.5 Flash wrote the transcripts from customer profiles, 14 weighted scenarios and 10 agents with a hidden skill of 0.6 to 0.9; Flash-Lite then rated each call from 0 to 10 (mean 5.83 over the base calls). The author reports about 12 hours and about 10 USD of credit for the transcripts. Two knowledge bases hold 175 business problems and 100 technical issues with their fixes.

**Shared configuration.** `gemini-2.5-flash` everywhere except rating and the agent's customer brief, no temperature or token cap set, `text-embedding-005` vectors, cosine distance, and **no vector index**: the index statement is commented out because 2,500 calls do not need one. That is the right call, and a useful reminder that brute force is fine at this size.

#### Action 1: a cheap yes or no before an expensive email

The follow-up lane is a gate, then a lookup, then a generation. The gate is one boolean per transcript. Here is a shortened extract of the real prompt ([source, MIT, David Babu](https://github.com/hazardscarn/TriLink/blob/5fbf7fd436231f3e211fcd958702bff9e67b9cc8/trilink_notebooks/bigquery_actions.ipynb); `...` marks triggers cut here):

```sql
AI.GENERATE_BOOL(
  CONCAT(
    'Analyze this customer service call transcript and determine if it requires email follow-up. ',
    'We want to err on the side of caution - SEND EMAIL FOLLOW-UP for ANY call that is NOT purely routine. ',
    'SEND EMAIL FOLLOW-UP if the call involves ANY of these: ',
    '1. Customer expressed ANY dissatisfaction, frustration, confusion, or unhappiness ',
    '3. ANY solutions, explanations, or troubleshooting steps were provided ',
    -- ... eight more triggers ...
    'ONLY skip email follow-up for these very limited routine cases: ',
    '- Simple payment made with confirmed success and happy customer ',
    -- ... three more skip cases ...
    'When in doubt, choose TRUE for email follow-up. Call transcript: "', call_transcript, '"'
  ),
  connection_id => 'us.vertex-ai-connection',
  endpoint => 'gemini-2.5-flash'
).result as email_needed
```

- `CONCAT` puts instructions and transcript in one string. If any piece is NULL the whole prompt becomes NULL, which is why some fields elsewhere in the notebook are wrapped in `COALESCE`.
- The skip cases are listed as carefully as the triggers. A boolean prompt needs both sides, or the model has to guess where the line is.
- `.result` is a real SQL boolean, so the next step can say `WHERE email_needed = TRUE` before anything is embedded or written.

Trigger 3 covers almost any support call, so this gate is tuned for recall: it saves money only on the most routine calls. Flagged transcripts are then embedded, `VECTOR_SEARCH` pulls the 3 nearest past calls, and a filter keeps neighbours rated above 6 and closer than 0.6. A second search takes the best business solution, and `AI.GENERATE` writes the email with a 15 USD discount cap.

![TriLink's follow-up lane counted: 96 simulated calls became 37 emails, and the writeup's 370 of 960 is both numbers times ten](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-18.webp)

The headline "370 of about 960 weekly calls" is a projection. The notebook holds **96 calls over eight days and 37 generated emails**, and the author multiplies both by ten. The count the gate flagged is never printed. It matters because the final query starts from the filtered neighbours: a flagged customer with no well-rated call among the 3 nearest gets **no email and no warning**. Only 24.4% of base calls are rated above 6, so that drop is probably common. A `LEFT JOIN` from the flagged calls would fix it, and Action 2 already does exactly that.

#### Action 2: coaching from better calls

For each of 84 calls in a week, across 10 agents, the query takes the 10 nearest past calls and keeps at most 3 that were rated above 6 and handled by **someone else**. Three prompts per call and three per agent turn those pairs into coaching notes, 282 generations in all. The filter looks at the rating of the single call, not at the agent's record, so "learn from high performers" really means "learn from calls that went well". That is arguably the better design, since a weak agent can still have one excellent call.

#### Action 3: churn, and a probability read the wrong way round

This is the cleverest lane on paper. A boosted-tree classifier in BigQuery ML scores a customer segment, `ML.EXPLAIN_PREDICT` returns the top features behind each score, SQL turns those features into English, and Gemini writes a retention email about the reasons this customer may leave. The filter that starts it ([same notebook](https://github.com/hazardscarn/TriLink/blob/5fbf7fd436231f3e211fcd958702bff9e67b9cc8/trilink_notebooks/bigquery_actions.ipynb), MIT):

```sql
FROM (
  SELECT *
  FROM ML.EXPLAIN_PREDICT(
    MODEL `database.mobile_churn_predictor`,
    (SELECT * FROM `database.mobile_churn_data`
     WHERE tenure_years > 1
       AND age < 30
       AND age>25
       AND mobile_churn = 0
       AND work_from_home_flag = True
       AND income_bracket = 'Upper_Middle'
    )
  )
  WHERE probability > 0.95
```

The inner query picks a marketing segment that has not left yet. The last line keeps "probability above 0.95" and the email prompt then calls it churn risk. But Google's [reference for `ML.EXPLAIN_PREDICT`](https://docs.cloud.google.com/bigquery/docs/reference/standard-sql/bigqueryml-syntax-explain-predict) defines `probability` as the probability **of the predicted class**. When the model predicts "stays", 0.96 means 96% sure the customer stays.

![Two customers from TriLink's stored output on a 0 to 1 scale: the printed probability belongs to the class "stays", so the real churn probability is the short side](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-19.webp)

The stored outputs show the misreading. Customer C00000005 is labelled "CRITICAL RISK" at 0.939 while the predicted class is 0, no churn. The arithmetic, with two real rows and two invented ones:

```python
# Toy: ML.EXPLAIN_PREDICT returns the probability of the PREDICTED class.
# The first two rows are from TriLink's stored notebook output; the last two are invented.
rows = [("C00004244", 0, 0.6457), ("C00000005", 0, 0.9390),
        ("invented_1", 1, 0.9700), ("invented_2", 0, 0.9650)]

def churn_probability(predicted, probability):
    return probability if predicted == 1 else 1 - probability

print("customer     predicted  probability  real churn prob  kept by >0.95  kept if fixed")
for cid, pred, p in rows:
    churn = churn_probability(pred, p)
    print(f"{cid:<12} {pred:<10} {p:<12.3f} {churn:<16.3f} {str(p > 0.95):<14} {churn > 0.95}")
```

```console
customer     predicted  probability  real churn prob  kept by >0.95  kept if fixed
C00004244    0          0.646        0.354            False          False
C00000005    0          0.939        0.061            False          False
invented_1   1          0.970        0.970            True           True
invented_2   0          0.965        0.035            True           False
```

The last row is the damage: a customer who is almost certain to stay lands on the retention list. We did not rerun BigQuery, so "the shipped list of 22 emails is mostly loyal customers" is **our inference**, but it has support. Of the 20 listed customers, 18 are on Unlimited plans, the plans with the lowest churn in the simulated data (12.3% against 48.7% for the 2 GB plan). A small scikit-learn replica we trained on the released CSV gives those same 20 a churn probability between 0.6% and 3.0%. The sentences built from the attributions probably point the wrong way too. The repair is one condition, `predicted_mobile_churn = 1`. The wider lesson is that no `ML.EVALUATE` call and no holdout check appear anywhere in the repository, and either could have raised the question.

#### Action 4: a photo as a column

A ticket has a text description and a photo. TriLink puts both into one prompt and asks for typed columns back:

```sql
FROM AI.GENERATE_TABLE(
  MODEL `database.gemini_flash`,
  (
    SELECT (
      'CUSTOMER PROFILE: ',
      -- ... profile, issue text and task list ...
      image_ref
    ) AS prompt,
    ticket_id, customer_id, technician_id, issue_description, gcs_uri
    FROM `database.active_customer_tickets_mm`
  ),
  STRUCT(
    "device_name STRING, hardware_or_software STRING,need_on_site_visit BOOL,urgency INT64, technician_report STRING ,diy_instructions STRING" AS output_schema
  )
)
```

`image_ref` is built earlier with `OBJ.FETCH_METADATA(OBJ.MAKE_REF(gcs_uri, connection))`: a pointer to the file, passed as one more element of the prompt tuple. The schema string is what makes the result useful, because `COUNTIF(need_on_site_visit)` then works with no JSON parsing.

![TriLink ticket triage from the stored output: urgency counts from 1 to 5, and 100 tickets split into 62 no visit, 36 visit and 2 with no answer](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-20.webp)

Of 100 tickets, 98 got an answer: 62 need no visit and 36 do, so the no-visit rate is 63.3% of triaged tickets. The other two had no image file and came back all NULL, silently. The urgency scale is lopsided, with 88 of 98 tickets at 3 or higher, and one urgency-5 case, a weak smoke alarm, was sent to do-it-yourself steps. A production version needs a safety rule outside the model for cases like that.

#### Action 5: an agent that only routes

A Google Agent Development Kit root agent hands the request to a call-centre assistant (4 tools) or a technician assistant (2 tools). Each tool is a Python function that fills a SQL template. The best detail is in the technician search: a match must be within distance 0.3, and the tool returns `has_relevant_solutions`, the only place in the project where the system can say "I have nothing for this". The weak detail is that user text is pasted straight into SQL, so an apostrophe breaks the query and injection is possible. Query parameters solve both.

**Evaluation and impact.** No quality metric, no labelled set, no comparison of prompts or models. The money is a model with stated assumptions: 62 avoided visits per 100 tickets x 200 USD x 10 x 52 weeks is 6,448,000 USD a year (the 6.4M claim), and 1,000 at-risk customers x 5 points x 700 USD is 35,000 a month, 420,000 a year. Both multiply correctly. Both also rest on unmeasured inputs, and the first treats the model's own "no visit" label as truth.

**Assessment.** The judges cited "a very clear impact for each one of the processes", and that is what won: each function is attached to a named person doing a named job, so breadth reads as a product rather than a feature tour. The repeated chain (cheap gate, find a precedent, generate) carries the design, and it transfers directly. What does not transfer is the trust. Two entries that did measure themselves, Grid Incident RAG (2nd) and Causal RAG (3rd), are far narrower. TriLink beats them on the rubric and loses to them on evidence, and its most advanced step holds the bug that a small evaluation would have been likely to catch.

### SpeakAura AI (Vector Search 1st, shafi5110 and biddahari)

**Problem.** People who stammer (the writeup cites about 70M worldwide, 11 to 12M in India) and their therapists, for whom therapy is costly and progress is hard to measure.

**What was published.** The writeup with SQL snippets and screenshots, a [Medium post](https://medium.com/@hariprasath0622/speakaura-ai-revolutionizing-speech-therapy-with-ai-8cd2484a5b02) and a feedback survey. When we checked on 2026-12-25, the GitHub repository returned 404 with no archived copy and the Cloud Run app returned a server error. Nothing below could be checked against code.

**Pipeline.** Audio goes to Cloud Storage and an Object Table, then `ML.TRANSCRIBE` with the Chirp model produces word-level transcripts. SQL and Python flag fillers, repetitions, prolongations, blocks and pauses. `AI.GENERATE` with an output schema writes a therapy plan. The transcript, its metrics and the plan are stored in one row next to an embedding from `gemini_embedding_001`, so a nearest-neighbour hit returns something a therapist can use. Therapy PDFs go through `ML.PROCESS_DOCUMENT` to ground a chat assistant, and `AI.FORECAST` projects a fluency score. Counting `ML.TRANSCRIBE`, that is seven functions.

![SpeakAura on one sentence: disfluencies marked in a word-level transcript, severity turned into a fluency score, and a forecast across sessions (illustrative values)](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-11.webp)

The search and the forecast are short enough to read whole (from the [CC BY 4.0 writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/ai-powered-speech-therapy-for-stammering-speakaura), by its authors):

```sql
FROM VECTOR_SEARCH(
    TABLE `{config.PROJECT_ID}.{config.DATASET_ID}.{config.ANALYSIS_RESULTS_EMBEDDINGS_TABLE_ID}`,
    'transcript_embedding',
    (SELECT @embedding AS transcript_embedding),
    top_k => {top_k}
)
ORDER BY distance ASC;
```

```sql
AI.FORECAST(
  (
    SELECT
      SAFE_CAST(JSON_VALUE(metrics, '$.severity_score') AS FLOAT64) * -100 + 100 AS fluency_score,
      processed_at
    FROM `bhack-471114.speakaura_ai_dataset.analysis_results_embeddings`
    ORDER BY processed_at
  ),
  data_col => 'fluency_score',
  timestamp_col => 'processed_at',
  horizon => {horizon},
  confidence_level => {confidence_level}
);
```

The first query embeds the current transcript and returns the closest stored ones. Nothing removes the current session, which has already been saved. The second turns severity into fluency (100 minus 100 times severity) and forecasts it. As published it has no user filter, so every speaker's sessions would form one series; the app may filter elsewhere.

**What the screenshots show.** With no metric reported, the team's own demo is the best evidence, and it can be counted by hand.

![SpeakAura's demo sentence as word chips: the app counts eight fillers and no repetitions, while three repeated phrases are visible](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-21.webp)

The app reports 28 words, 8 fillers, 0 repetitions, severity 0.2857 (8 / 28) and a fluency of 71.4%. The transcript contains "my name is" twice in a row, "Julian" twice in a row and "I, I". Three simple rules of our own find them:

```python
# Toy: count disfluencies on SpeakAura's own demo sentence (transcript from the
# team's screenshot). The rules are ours, NOT the team's code.
import re
text = ("My name is uh, my name is uh, dammit uh, Julian uh, Julian uh, um, "
        "I, I can't say it, uh, Juliana, Julian, oh, it's so stressful, uh,")
words = re.findall(r"[a-z']+", text.lower())
FILLERS = {"uh", "um"}
fillers = sum(w in FILLERS for w in words)
content = [w for w in words if w not in FILLERS]

def repeated_words(seq, max_len=3):
    hits, i = [], 0
    while i < len(seq):
        for n in range(max_len, 0, -1):          # longest repeated phrase first
            if i + 2 * n <= len(seq) and seq[i:i+n] == seq[i+n:i+2*n]:
                hits.append(" ".join(seq[i:i+n])); i += n; break
        else:
            i += 1
    return hits

reps = repeated_words(content)
app_total = len(words)
print("words:", len(words), " fillers:", fillers, " repeated phrases:", reps)
print(f"filler-only severity : {fillers / app_total:.4f}  fluency {100 - 100*fillers/app_total:.1f}")
both = fillers + len(reps)
print(f"with repeated phrases: {both / app_total:.4f}  fluency {100 - 100*both/app_total:.1f}")
```

```console
words: 28  fillers: 8  repeated phrases: ['my name is', 'julian', 'i']
filler-only severity : 0.2857  fluency 71.4
with repeated phrases: 0.3929  fluency 60.7
```

Our counting is one reasonable convention, not a clinical scale. The point is the gap: the published score behaves like a filler rate, and counting the repeats moves fluency from 71.4% to 60.7%. Two more screenshots need the same care. The similar-case demo returns distance 0.0000, which is the query finding itself, and the forecast tab prints "nan%", since all 15 sessions fall on one day.

**The team knew the hard part.** Their survey says it plainly: "Currently available ASR models struggle to accurately detect disfluencies (pauses, repetitions, prolongations)". That is a structural problem. Speech recognition is trained to produce clean text, and stammer scoring needs exactly what it cleans away. The sentence is not in the writeup, and it is the most useful one the team wrote.

**Assessment.** The entry won with a sympathetic user, a complete loop (speak, score, plan, track) and an app to look at; "reduces therapist prep time by 40%+" comes with no method. The loop carries the result, and the measurement under it is the fragile part, because severity, plan, dashboard and forecast all inherit its error. The Vector Search core also matches transcript **text**, so two people reading the same script look alike however they speak. A vector of disfluency rates would fit the job better. What transfers: store the outcome next to the vector, exclude the query row, partition by user, and refuse to draw a forecast from one day of history. Compared with TriLink it tells a more human story and offers less to verify.

### OncOmix AI (Multimodal 1st, team MASHUP)

**Problem.** Oncology clinicians and researchers must connect a patient's profile to a fast-moving literature, and they distrust ungrounded AI.

**What was published.** A [repository](https://github.com/sharath6umich/OncOmix-AI-BigQuery.git) (CC BY 4.0) with one 42-cell notebook that keeps its outputs, plus a [Medium summary](https://medium.com/@mayakalyan08/oncomix-ai-bigquery-powered-multimodal-insights-for-personalized-oncology-research-and-care-d579b849ec9b). The notebook answers several things the writeup leaves open, including the model names.

**Data.** 500 breast-cancer cases from the public TCGA tables in BigQuery, joined with BigFrames into one table of 69 columns. "Multimodal" here means structured measurements plus text, not images or audio. For the literature, the writeup speaks of "thousands" of abstracts; the notebook finds 1,138 matches on PubMed and **fetches 300**. The 1,000 rows it later embeds are exactly its `LIMIT`, and since each run appends to the table, they are most likely the same papers loaded more than once (our inference).

**Pipeline.** The neat move is turning a table row into a search sentence, such as "breast cancer ER negative PR negative HER2 positive". The sentence is embedded with `text-embedding-005`, `VECTOR_SEARCH` returns the 10 nearest abstracts by cosine, a Python reranker keeps 3, and the similarity is labelled Strong (0.75 and up), Moderate (0.60 and up) or Weak. `gemini-2.0-flash-lite-001` at temperature 0.2 then writes a six-bullet summary. It sees the first 2,000 characters of **one** abstract and the titles of three, and it copies the titles between markers instead of writing references itself. That marker trick is cheap and it does prevent invented titles. It does not tie any claim to a sentence in a paper.

The reranker holds a useful warning. It adds 0.5 when a paper mentions HER2 and the query contains "her2". Every query contains it, because the sentence says either "HER2 positive" or "HER2 negative". So every patient gets the HER2 boost, and 0.5 dwarfs the 0.01 to 0.03 gaps between neighbours.

**The Literature Validation Score.** For 14 cohort events the notebook scores how well the literature covers them ([cell 35](https://github.com/sharath6umich/OncOmix-AI-BigQuery/blob/d64a3b412496a9847ff09db9d5597a63a7ed8000/oncomix-ai.ipynb), CC BY 4.0, by the authors):

```python
# normalize helper
def _norm(v):
    v = pd.to_numeric(v, errors="coerce")
    if v.isna().all(): return v.fillna(0.0)
    mn, mx = v.min(), v.max()
    if pd.isna(mn) or pd.isna(mx) or mx <= mn:
        return v.fillna(0.0).apply(lambda _: 0.0)
    return (v - mn) / (mx - mn)

# components
log_hits = np.log1p(evsrc["pmid_hits_per_event"].astype(float))
best_dist = evsrc["best_event_distance"].astype(float)
comp_hits = _norm(log_hits).fillna(0.0)
comp_dist = (1.0 - _norm(best_dist)).fillna(0.0)   # lower distance => higher score
evsrc["literature_validation_score"] = (0.7*comp_hits + 0.3*comp_dist).round(3)
```

`_norm` stretches each column so the lowest event gets 0 and the highest gets 1. `log1p` softens large paper counts. The last line mixes 70% paper count with 30% closeness. Two consequences follow. The score is only a rank inside this list of 14: the last event scores 0.000 while still having 37 papers. And cohort data does not enter it, so it measures literature footprint alone. A separate "impact" number holds the cohort side.

![OncOmix's 14 cohort events by literature score and cohort impact: of the markers the writeup calls high on both, only ESR1 is](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-22.webp)

**The conclusion against its own table.** The writeup names ERBB2, ESR1 and BRCA1/2 as "high impact + high evidence". From the stored output:

| Event | Impact | Papers | Literature score |
| --- | --- | --- | --- |
| ERBB2, high expression | 0.080 | 117 | 0.980 |
| ERBB2, mutated | 0.240 | 92 | 0.715 |
| BRCA2, mutated | 0.122 | 82 | 0.675 |
| BRCA1, mutated | 0.000 (too few cases) | 80 | 0.675 |
| ESR1, high expression | 1.055 | 73 | 0.658 |
| TP53, mutated | 0.733 | 79 | 0.591 |
| PD-L1, high expression | 1.588 | 42 | 0.290 |
| LAG3, high expression | 1.725 | 43 | 0.156 |
| CTLA4, high expression | 1.814 | 40 | 0.151 |

Only ESR1 is high on both. The immune markers top the impact column partly by construction, because the component they are scored against is built from six genes that include them. All 14 events also carry the evidence label "high", so the "under-explored" group is a reading of the chart, not a computed class.

**Evaluation.** Three example summaries, chosen for the highest similarity. There is one accidental experiment: the same case was generated twice on the same day, and a key mutation drives the verdict in one run and is absent from the other. At temperature 0.2, that is a direct look at run-to-run instability. The authors do call it a research prototype, not for clinical use, and warn that the immune gap may come from their limited literature slice.

**Assessment.** The judges praised the problem statement, and it is strong: nobody can read the literature for every patient. Real public data already in the warehouse, a readable chain and visible disclaimers carry the entry. The scores are its weak point, since they look like validation and are ranks inside a small corpus tilted by the HER2 boost. Row to sentence, marker-copied references and a fixed label set per question all transfer. Before reusing it, overwrite instead of append when loading, test a boost on cases that should not trigger it, and plot a claim before writing it.

## 8. The 2nd places: where the measurement lives

### The AI Patent Analyst (Generative AI 2nd, Veysel Serifoglu)

**Problem.** IP teams reading patent PDFs by hand to find functionally similar components.

**Data.** 403 PDFs (197 English, the other 206 French or German) from Google's public Labeled Patents bucket, joined to the matching BigQuery public table.

**Pipeline, all in BigQuery:** an Object Table over the PDFs; multimodal `ML.GENERATE_TEXT` with Gemini 2.5 Flash extracts title and summary and describes the drawings; `AI.GENERATE_TABLE` with an "expert analyst" prompt builds a nested component, function and interconnection graph; then `gemini-embedding-001` produces **two vectors per component**, one for what the component does and one for the patent it sits in, blended by a SQL function with 0.7 weight on function and 0.3 on context, then searched with `VECTOR_SEARCH`.

The blend is the one genuinely clever retrieval idea in the field, and it is easy to see why with a toy:

```python
# Illustrative toy of the Patent Analyst's dual-embedding blend (0.7 function,
# 0.3 context) followed by a cosine nearest-neighbour search. Invented 3-d vectors;
# the real system used gemini-embedding-001 inside BigQuery. NOT the team's code.
import numpy as np

def unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)

def blend(function_vec, context_vec, w_function=0.7):
    return unit(w_function * unit(function_vec) + (1 - w_function) * unit(context_vec))

components = {   # (what the part does, what the whole patent is about)
    "hinge in a folding phone": blend([0.9, 0.1, 0.0], [0.1, 0.9, 0.1]),
    "hinge in a car door":      blend([0.9, 0.0, 0.1], [0.0, 0.1, 0.9]),
    "battery in a phone":       blend([0.0, 0.2, 0.9], [0.1, 0.9, 0.1]),
}
query = unit([1.0, 0.1, 0.05])   # "a part that lets two rigid panels rotate"
for name, vec in sorted(components.items(), key=lambda kv: -float(kv[1] @ query)):
    print(f"{float(vec @ query):.3f}  {name}")
```

```console
0.931  hinge in a folding phone
0.902  hinge in a car door
0.133  battery in a phone
```

![The dual-embedding blend: 0.7 function plus 0.3 context puts a car-door hinge beside a phone hinge (toy scores, illustrative)](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-9.webp)

The car-door hinge lands next to the phone hinge because 70% of each vector describes what the part does, and the battery, which shares the phone hinge's patent context, falls far behind. That is the behaviour an engineer hunting for prior art across industries wants. (The math of why a weighted sum of unit vectors behaves this way is in the [geometry of embeddings post](/blog/machine-learning/mathematics/vectors-dot-products-and-the-geometry-of-embeddings).)

**Evaluation.** No retrieval metric. The claim is 605 expert-hours and over 90,000 USD manual against 15 minutes and under 20 USD, "over 4,500x ROI" (90,000 / 20 = 4,500, so it holds at the stated bounds). Recomputed throughput: 403 in 15 minutes is 1,612 an hour; the manual 403 over 605 hours is 0.67, where the writeup says about 0.6.

### ReDrugAI (Vector Search 2nd, Ting-Wei Chu and Hung Yu Hsiao)

**Problem.** Find approved drugs with known safety that might treat another disease, especially rare diseases with few treatments.

**Data.** The Open Targets Platform in its BigQuery public dataset form: drugs, targets, diseases, mechanisms of action (MoA) and known drug associations.

**Method.** Disease names, synonyms and descriptions are embedded with `text-embedding-005` (768 dimensions) behind a vector index, and `VECTOR_SEARCH` keeps diseases within cosine distance 0.3 of the target. MoA descriptions are embedded too, with pairwise similarities precomputed. A candidate's base score is its best MoA similarity to known treatments, multiplied by a tier: x1 for MoA only, x2 for a shared binding target, x5 for an exact MoA and target match. The final score adds half the mean score from similar diseases:

$$
\text{final}(d) = s_{\text{primary}}(d) + 0.5 \cdot \frac{1}{K}\sum_{k=1}^{K} s_{\text{similar},k}(d)
$$

A toy with invented numbers shows how the tiers and the similar-disease term interact:

```python
# Illustrative toy of ReDrugAI's published scoring rule. NOT the team's code:
# the drugs, similarities and targets below are invented to show the arithmetic.
TIER = {"moa_only": 1.0, "shared_target": 2.0, "exact_moa_and_target": 5.0}

def candidate_score(max_moa_sim, tier):
    return max_moa_sim * TIER[tier]          # base in [0, 1] times tier multiplier

primary = {"drug_A": candidate_score(0.62, "moa_only"),
           "drug_B": candidate_score(0.41, "shared_target"),
           "drug_C": candidate_score(0.18, "exact_moa_and_target")}
similar = {"drug_A": [candidate_score(0.30, "moa_only"), candidate_score(0.25, "moa_only")],
           "drug_B": [candidate_score(0.10, "moa_only"), candidate_score(0.05, "moa_only")],
           "drug_C": [candidate_score(0.90, "shared_target"), candidate_score(0.70, "shared_target")]}

final = {d: primary[d] + 0.5 * sum(similar[d]) / len(similar[d]) for d in primary}
for d, s in sorted(final.items(), key=lambda kv: -kv[1]):
    print(f"{d}: primary={primary[d]:.3f}  similar_mean={sum(similar[d])/2:.3f}  final={s:.3f}")
```

```console
drug_C: primary=0.900  similar_mean=1.600  final=1.700
drug_B: primary=0.820  similar_mean=0.075  final=0.857
drug_A: primary=0.620  similar_mean=0.275  final=0.758
```

Drug C has the weakest raw similarity (0.18) and ends first: the x5 tier lifts it to 0.9 and neighbouring diseases add 0.8. The multipliers are a hand-set prior, defensible for pharmacology but not ablated in the writeup.

**Evaluation, the strongest of the 11.** A leave-one-out test on 100 randomly sampled diseases: hide the known drugs, recommend, and check exact drug-ID overlap. Recall is 21.55% for the overall top 10, 23.90% for the similar-disease top 5, and 45.44% combined; the two parts sum to 45.45, so the combined figure is their sum within rounding. The team argues the other 54.56% are candidates rather than failures, which is an interpretation, not a validated claim. Whether any generative step exists is unclear from the writeup.

![ReDrugAI: tier multipliers reorder a toy ranking (illustrative), and the team's leave-one-out recall on 100 diseases](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-12.webp)

**What it bought.** The judges cited the drug-discovery cost impact, but the reusable part is the test: hiding known answers and checking they come back is the cheapest honest retrieval evaluation, and only one winner ran it.

### Grid Incident RAG (Multimodal 2nd, Reza Madani)

**Problem.** Cross-incident patterns hidden in 153 California Public Utilities Commission wildfire reports of 20 to 200 pages each.

**What was published.** An MIT-licensed [repository](https://github.com/srmadani/Grid-Incident-Rag) whose 1,766-line detailed README holds all the SQL in 13 phases, a [Medium post](https://medium.com/@seyyedreza.madani/turning-153-wildfire-pdfs-into-answers-a-sql-only-rag-system-88ca9982a5fe) and an app. It is the only entry of the ones we could check that documents its failures day by day. The team's public PDF bucket no longer exists, so a replay has to start from the [CPUC page](https://www.cpuc.ca.gov/industries-and-topics/wildfires/wildfires-staff-investigations).

**Pipeline.** An Object Table over the PDFs; Document AI layout parsing with a chunk size of 250, which worked on 130 of 153 files (85%); `textembedding-gecko` vectors with 768 dimensions; and a SQL function, `ask_llm`, that fetches the 8 nearest chunks and asks `gemini-2.5-flash` at temperature 0.3 to answer "using ONLY the context below". There is no vector index, since brute force is enough for about 3,200 rows. A separate function adds optional filters on utility, year and fire-threat tier. A BigQuery ML K-Means model yields four risk profiles.

![Grid Incident RAG as a funnel from 153 PDFs to 126 incident records, with the judged test on 358 questions](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-15.webp)

**Extraction, and why the neat function lost.** The first version used `AI.GENERATE_TABLE` for four fields. For the full set of six tables (40 columns, 35 of them distinct) the README says it "failed because the model occasionally returned conversational text ... crashing the entire query". The replacement is less elegant and more robust: several parallel `ML.GENERATE_TEXT` passes that return delimited strings, cut up with `SPLIT` and `SAFE_OFFSET`. One bad row then becomes a NULL instead of killing the job, and the run takes 1 to 2 minutes against 20 or more projected for the row-by-row loop. TriLink and ESG had no such trouble with the typed function, on far smaller row counts or schemas.

**The chunk rebuild.** This is the best engineering idea in the entry. Recall was poor because facts were cut across chunk borders. Parsing again would cost the 32.50 USD parsing bill a second time, so the team glued neighbours together in SQL ([source, MIT, Seyyedreza Madani](https://github.com/srmadani/Grid-Incident-Rag/blob/a1a95137bc1ec9bb15674a2b7a17e67adf6216a7/detailed_readme.md?plain=1#L1129-L1155)):

```sql
windowed_chunks AS (
  SELECT
    uri, chunk_num, content, page_start, page_end,
    LAG(content) OVER (PARTITION BY uri ORDER BY chunk_num) as prev_content,
    LEAD(content) OVER (PARTITION BY uri ORDER BY chunk_num) as next_content
  FROM ordered_chunks
),
overlapped_chunks AS (
  SELECT
    uri,
    CONCAT('chunk_', CAST(chunk_num AS STRING)) as chunk_id,
    CONCAT(
      IFNULL(SUBSTR(prev_content, -CAST(LENGTH(prev_content) * 0.2 AS INT64)), ''),
      content,
      IFNULL(SUBSTR(next_content, 1, CAST(LENGTH(next_content) * 0.2 AS INT64)), '')
    ) as content,
    page_start, page_end
  FROM windowed_chunks
)
SELECT * FROM overlapped_chunks
WHERE LENGTH(content) BETWEEN 200 AND 3000;
```

`LAG` and `LEAD` bring in the previous and next chunk of the same PDF. The two `SUBSTR` calls take the last 20% of one and the first 20% of the other, and `IFNULL` covers the first and last chunk of a file. The final filter drops fragments and giants, which takes 3,334 chunks down to the 3,229 that are served. Embedding them again costs about 0.10 USD.

![Grid Incident RAG's chunk rebuild: a chunk takes 20% from each neighbour, and citation recall goes from 47.8% to 64%, then 58.9% in the final run](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-23.webp)

| Metric | Original chunks | Overlap plus length filter | Change |
| --- | --- | --- | --- |
| Citation recall | 47.8% | 64% | +16.2 points |
| Correctness (1 to 5) | 3.2 | 3.76 | +0.56 |
| Empty answers | some | none | |
| Chunks | 3,334 | 3,229 | -3.1% |

This before-and-after is the closest thing to an ablation in the entries we could check, so it deserves a careful reading. Overlap and filtering changed together, so neither effect is isolated. And 64% disagrees with the 58.9% reported everywhere else, including the notebook's live output. Against that final figure the gain is 11.1 points: still clearly the largest lever they found, and smaller than the "33%" headline.

**Evaluation.** The team built 358 questions from its own extracted tables ("What utility company was involved in ...?"), answered them, and asked the same Gemini model to grade: correctness 3.76 of 5, faithfulness 100%, citation recall 58.9%. The scale is admirable. Three details set the limits:

- **Faithfulness was graded blind.** The judge prompt receives the question, the expected answer and the reply, never the retrieved text. It cannot know whether the reply was grounded, so the 100% means little.
- **Citation recall is retrieval recall at 8 chunks.** Citations are simply every document among the retrieved chunks. In about 41% of questions the right file was not there.
- **The answer key has errors.** The team's preview shows people's names in the incident-name column, and the same fire can appear in several rows. Some misses belong to the key, not the system.

The [LLM-as-a-judge failure modes post](/blog/paper-reading/ai-interpretability/one-token-to-fool-llm-as-a-judge) is a good companion on how far to trust such a grader.

![Grid Incident RAG's bill: 33.94 USD of one-off cost, almost all document parsing, beside a 5.63 USD monthly forecast for 1,500 queries](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-24.webp)

**Cost.** The one-off listed cost is **33.94 USD**: 32.50 for parsing 2,600 pages, 1.34 for the evaluation and 0.10 for embeddings. The reported total of 39.57 adds 5.63, which is a forecast for one month of 1,500 queries (0.00375 USD each), not money spent. The extraction calls are not listed, and the short README gives a different split, so read "parsing is the bill" as true of the listed items only.

**Assessment.** The fit is excellent, since engineers and regulators want patterns across reports rather than one more summary. Layout-aware parsing and a diagnosis that pointed at retrieval, not generation, carry the result. The pattern percentages, such as conductors in 67% of equipment failures, are fragile because they count rows that contain duplicates. Take home the SQL overlap trick, NULL-safe parsing of model output, and separate lines for one-off and monthly cost. And give the faithfulness judge the context.

## 9. The 3rd places and the honorable mentions

### ESG and Financial Reports Insights Agent (Generative AI 3rd, intellitrend)

![ESG Insights: one annual PDF becomes a typed row (the team's BMO 2021 example), then a five-year forecast (illustrative curve)](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-10.webp)

**What.** Analysts and ESG researchers hand-copy metrics out of 200-page annual and sustainability reports whose formats never match. Annual and sustainability PDFs go through an Object Table into `ML.GENERATE_TEXT` with Gemini 2.5 Pro at temperature 0, then `AI.GENERATE` answers a block of 50-plus predefined questions, and `AI.GENERATE_TABLE` extracts a 50-plus field schema (revenue, net income, EPS, Scope 1 to 3 emissions, diversity); CASE logic keeps financial fields for annual reports and ESG fields for sustainability ones. `AI.FORECAST` with TimesFM 2.0 gives five-year revenue forecasts at 95% confidence, and BigFrames plus Looker Studio handle the views.

**Why it worked here.** The judges' note is about workload: one pipeline turns a folder of reports into a comparable table, and time saved for analysts is exactly the 15-point metric line. The team's speed claim is 52 documents of about 200 pages in under 3 minutes.

**What to discount.** The writeup contradicts itself on its corpus (52 pharma files in one section, 32 bank reports in another), measures no extraction accuracy against the PDFs, and its "Agent" uses no tools. A schema guarantees the right columns, not the right numbers.

### Causal RAG (Vector Search 3rd, laoyu84)

![Causal RAG: a hand-built causal graph, generated code that prints facts, and a filtered vector search for evidence](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-13.webp)

**What.** The target is the 10-K "why" question that plain RAG fails, such as what drove Salesforce's FY2025 net-margin rise. The [repository](https://github.com/Laoyu84/bq_causal_rag) (CC BY 4.0) is one 361-line agent plus two CSV files: an income statement for FY2015 to FY2025 and a balance sheet for FY2018 to FY2025, Salesforce only. The parsing code, the graph rows and the evaluation script are not included.

**How.** Six to eight Gemini 2.5 Flash calls answer one question, all through `ML.GENERATE_TEXT`:

1. Name the company, then classify the question as income statement, balance sheet or other.
2. Fetch the graph for that statement. Its edges carry a plus or minus sign: net income is plus income before tax, minus tax provision; gross profit is plus revenue, minus cost of goods; and so on down.
3. Write Python that prints facts only, run it, and keep what it prints.
4. Act as a consultant and turn graph plus facts into insights.
5. Write a complete `VECTOR_SEARCH` statement with company and year filters, fetch supporting passages, and write the final answer.

"Causal" needs a footnote. The graph is a tree of **accounting identities**, and the writeup itself says "deterministic accounting principles". It cannot discover that a price rise lost customers. What it can do is tell the model which lines to drill into, in which order and with which sign, and for a margin question that is most of the work.

Step 3 is the heart of it ([source, CC BY 4.0, Lao Yu](https://github.com/Laoyu84/bq_causal_rag/blob/fca5ba5efded2952b7ee6244517591d9a1210f78/causal_rag.py#L125-L151), commented-out debug lines removed):

```python
        code_generated = completion(
            analytics_prompt,
            temperature=0.9
        )

        code_generated = code_generated.replace("```python", "").replace("```", "").strip()

        stdout_buffer = io.StringIO()
        try:
            sys_stdout = sys.stdout
            sys.stdout = stdout_buffer

            exec_namespace = {}
            exec(code_generated, exec_namespace)
            analyzed_facts = stdout_buffer.getvalue()
            error_msg = None
            break
        except Exception as e:
            error_msg = f"{str(e)}\nTraceback:\n{traceback.format_exc()}"
            error_msg = error_msg.replace("'", "")
            analyzed_facts = f"Error: {error_msg}"
        finally:
            sys.stdout = sys_stdout
    return analyzed_facts
```

The model returns a program. Its fences are stripped, standard output is pointed at a buffer, and `exec` runs it in an empty namespace, so `print` becomes the channel that carries facts back. Success leaves the retry loop. Three things to fix before copying it. The traceback is stored but never shown to the model, so a retry just samples again. After three failures the string "Error: ..." is passed on **as if it were facts**. And `exec` on model output with no sandbox is unsafe anywhere outside a demo.

**The evaluation, transcribed.** The results sit in an image in the writeup, scored with filled circles. Fractions are our reading of the circles.

![Causal RAG's ten questions scored for three systems with filled circles: 3 full marks for plain RAG, 6 for Gemini 2.5 Pro, 10 for Causal RAG](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-25.webp)

| Question type (count) | Plain RAG | Gemini 2.5 Pro, thinking | Causal RAG |
| --- | --- | --- | --- |
| Basic fact (2) | 1 full | 2 full | 2 full |
| Calculation (3) | 1 full | 2 full | 3 full |
| Drivers (2) | 1 full, 1 half | 2 full | 2 full |
| Trends (3) | 1 quarter, 2 failed | 3 not available | 3 full |
| **Full marks of 10** | **3** | **6** | **10** |

The three "not available" cells are Pro returning internal errors on eight filings at once. That is a tool failure, not a wrong answer. On the seven questions both could answer, the gap to Pro is **one question**, a growth rate. And there is no run without the graph, so the most original part is untested. Five of the ten questions need only a clean table and arithmetic.

We recomputed the answers from the CSVs and the system's own outputs hold up: net margin went from 11.87% to 16.35%, revenue grew 20.06% a year from FY2018 to FY2025. The human summary slipped where the machine did not. The writeup says costs of goods "increased by only 1.7%", but 1.70 is the **fall in percentage points** of revenue, and the cost itself rose 1.19%.

**Assessment.** Moving arithmetic out of the language model into code over a clean table carries the gain; the graph is a plausible but unproven addition. It is fragile outside its demo, since a question about another company would be computed on Salesforce numbers. The judges noticed the filtered search that Gemini writes for itself, a pattern that transfers well, as does the split between an analyst that only prints facts and a consultant that only interprets. It pairs well with the [advanced RAG for financial documents post](/blog/machine-learning/ai-agent/advanced-rag-financial-documents) and the [graph RAG guide](/blog/machine-learning/large-language-model/graph-rag-complete-guide-with-case-studies).

### Auto-Updating Documentation (Multimodal 3rd, Illya Moskvin and Jacob Bridges)

![Auto-Updating Documentation: only ephemera newer than the last verified document feed the next version, which a human approves](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-16.webp)

**What.** Decisions made in chat never reach the docs. The design takes the last verified document and its timestamp, collects newer "ephemera" (Slack JSON, Zoom transcripts, change requests, PR summaries) from an Object Table, and asks `gemini-2.0-flash-lite`, seed 12345, for the next version. The whole implementation is five SQL files in a [CC BY 4.0 repository](https://github.com/jacobbridges/kaggle-bigquery-ai-2025-public), one per tutorial stage.

**How.** It is a **fold**, not one big prompt. Each message triggers one rewrite of the complete document, and the result is the input to the next. The core of [stage four](https://github.com/jacobbridges/kaggle-bigquery-ai-2025-public/blob/d4ed498f070fc2c7eb9c989248576c90538b321f/queries/04-multiple-documents.sql#L120-L149), by its authors:

```sql
  FROM
    annotated_ephemera
  LEFT JOIN
    annotated_prompts ON (
      annotated_prompts.document_type = final_document.document_type
      AND annotated_prompts.ephemera_type = annotated_ephemera.ephemera_type
    )
  WHERE
    annotated_ephemera.epoch > final_document.epoch
    AND annotated_prompts.template IS NOT NULL
  ORDER BY
    annotated_ephemera.epoch ASC
)
DO
  SELECT ephemera;
  SET current_ephemera = ephemera.content;
  SET final_document = (
    SELECT
      STRUCT(
        AI.GENERATE(
          REPLACE(
            REPLACE(ephemera.prompt_template, "{EPHEMERA}", current_ephemera),
            "{DOCUMENT}",
            final_document.content
          ),
          connection_id => "us.test_connection",  -- Change this!
          endpoint => 'gemini-2.0-flash-lite',
          output_schema => 'output STRING',
          model_params => JSON '{"generation_config":{"seed": 12345}}'
        ).output AS content,
```

The `epoch >` line is the time cut. The join makes the prompt table a **routing table**: a source with no prompt for this document type simply has no say. `ORDER BY ... ASC` plus `SET final_document` is the fold, so a later message sees earlier edits.

| Document | Slack | Zoom | Change request | PR summary |
| --- | --- | --- | --- | --- |
| Project spec | yes | yes | yes, "the document is the decision" | none |
| Documentation | only if docs or code changes are mentioned | none | none | yes |

![Nine messages on a timeline: four are too old, one has no prompt, and four rewrite the documentation one after another](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-26.webp)

In the final demo, four of nine messages survive both filters, so the documentation is rewritten four times. The same control flow as a toy with a stub in place of the model:

```python
# Toy of the timestamp cut plus prompt routing. Not the team's code; the "model"
# is a stub that appends a note, so the control flow is visible.
PROMPTS = {("project_spec", "slack"), ("project_spec", "zoom"),
           ("project_spec", "change_request"),
           ("documentation", "slack"), ("documentation", "pr_summary")}

def fold(document, doc_type, doc_day, events):
    calls = 0
    for day, source, note in sorted(events):              # oldest first
        if day <= doc_day:
            print(f"day {day} {source:<14} skipped: older than the document"); continue
        if (doc_type, source) not in PROMPTS:
            print(f"day {day} {source:<14} skipped: no prompt for this pair"); continue
        document = document + [note]                      # AI.GENERATE goes here
        calls += 1
        print(f"day {day} {source:<14} rewrite {calls}")
    return document

events = [(2, "slack", "old idea"), (4, "slack", "add HEAD endpoint"),
          (4, "pr_summary", "document two params"), (5, "change_request", "new scope"),
          (7, "pr_summary", "status becomes complete")]
print(fold(["API docs v1"], "documentation", 3, events))
```

```console
day 2 slack          skipped: older than the document
day 4 pr_summary     rewrite 1
day 4 slack          rewrite 2
day 5 change_request skipped: no prompt for this pair
day 7 pr_summary     rewrite 3
['API docs v1', 'document two params', 'add HEAD endpoint', 'status becomes complete']
```

**What went wrong for them.** A commit message records a failure the writeup omits: "Sometimes Gemini would return an ephemera summary instead of updating the document". In a fold that is serious, since one bad step becomes the input of every later step. The fix was prompt wording; a check on length or on the size of the diff would be sturdier. The final demo also shows why the human gate matters: the PR summary says the new filter "can only filter into the future", and that limit never reaches the generated docs.

**Assessment.** No metric, cost or comparison was published. One function and a toy dataset, partly written with Claude Sonnet 4, won on a crisp problem statement, which the judges named. The time cut plus routing by prompt row carries the design and transfers to any incremental update. The cost is that every message rewrites the whole document, so spend grows with messages times length and small drift accumulates. Asking the model for a patch rather than a full copy would address both. It is the opposite bet to TriLink: one idea, fully explained.

### Patent Intelligence (Honorable Mention, sl02)

**What.** The largest data in the field: 49,184,081 Google Patents rows profiled, then 2.9M English patents from January to June 2024 (14.4 GB) made searchable for prior-art researchers whom keyword search fails. The GitHub repository now returns 404, so this section rests on the writeup, its charts, a [Medium post](https://medium.com/@laxmsun_33290/patent-intelligence-semantic-search-for-innovation-discovery-bd526f3891d1) and a [notebook](https://www.kaggle.com/code/laxmsun/patent-intelligence-semantic-search-for-innovatio?scriptVersionId=262939955) with no stored outputs.

**How.** Title plus abstract is embedded **outside** BigQuery with `all-MiniLM-L6-v2` (384 dimensions) on a Kaggle GPU, loaded into a table partitioned by month, and searched **inside** with `VECTOR_SEARCH`. Each hit is then explained by embedding its sentences again and showing up to three that sit closest to the query. That last step is a cheap, honest form of explanation, since the user can read the evidence.

![Patent Intelligence's two measured lessons: 362.5 projected hours in the warehouse against 6.5 on a GPU, and 84.1% fewer bytes scanned with a one-month filter](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-27.webp)

**Why embed outside.** The author tried the native route three times, and the log of attempts is worth more than the conclusion:

| Route | Rows | Time | Outcome |
| --- | --- | --- | --- |
| `ML.GENERATE_EMBEDDING`, one job | 5.7M | stopped after 30 min | abandoned |
| Stored procedure, batches of 2,000 | not given | "still too slow" | abandoned |
| Batches of 5,000 with logging | 48,000 | 6 h | finished, 0.45 s a row |
| Native, projected | 2.9M | 362.5 h (15.1 days) | never run |
| MiniLM on a Kaggle GPU | 2.9M | 6.5 h | shipped, 55.8 times faster |

It is not a like-for-like race: MiniLM is a small model, the native model is not named, and quota limits were not separated from raw speed. The transferable habit is the third row. Time a small batch, multiply, and decide before committing.

**Pruning and latency.** A one-month filter cut bytes scanned by 84.1%, and three months by 52.5%, close to what the partition arithmetic predicts (83.3% and 50%). The time gain was only about 12%, and the full window, which prunes nothing, also "gained" about 6%, so most of that is noise. Vector search averaged 3.0 s on Kaggle, and explanations added about 2.2 s.

**Semantic against keyword.** On 10 queries, semantic search returned 300 results and keyword 180, with 5 shared. The chart prints keyword uniqueness as 58.3%, which divides 175 by the wrong total. The right share is 175 / 180 = 97.2%, almost the same as the 98.3% for semantic search. The two methods find different things, and nothing here says which finds better ones. The author says so too: relevance needs expert labels.

**Assessment.** One architecture decision, backed by a measurement, carries this entry. The judges' note mentions "the time costs of each", a sign the numbers were read. The quality claim is the weak half: score bands with no calibration, 10 queries and no labels. The AI Patent Analyst works on the same domain with 403 PDFs and goes deep on each; this one goes wide and shallow. Label even those 10 queries by hand and it would have had the best retrieval evidence of the two.

### CLARIS (Honorable Mention, Tiyab K.)

**What.** County-level storm risk for property and casualty insurers, from two NOAA datasets in BigQuery. A [notebook](https://www.kaggle.com/code/tiyabk/county-level-augmented-risk-intelligence-system) of 69 cells, a [repository](https://github.com/ktiyab/CLARIS) of SQL and prompts the writeup does not link, and two Substack essays ([part 1](https://ktiyab.substack.com/p/pattern-matching-at-scale-with-bigquerys), [part 2](https://ktiyab.substack.com/p/pattern-matching-at-scale-with-bigquerys-617)) explain the design. The public notebook has **no stored outputs**, so there is no evidence of a single result.

**How.** Plain SQL first builds a table per county: 75-year totals, worst event, five-year trend, 30-day activity and a rule-based class. Then Gemini 2.5 Flash is used three ways. `ML.GENERATE_TEXT` writes underwriting and monitoring narratives (a comparative prompt is built but never sent). `AI.GENERATE_TABLE` returns a risk score, tier and premium factor. `AI.GENERATE_BOOL` raises three alerts per county. Narratives and classes run on the first 100 counties by code; the alert query reads the full table.

![CLARIS's digit ladder: 7 digits mean millions, 9 hundreds of millions, 10 or more billions, and each rung needs a different number of threats to alert](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-28.webp)

**The digit trick.** The alert prompt tells the model to count digits instead of comparing values: 10 or more means billions, 9 hundreds of millions, 8 tens of millions, 7 millions, anything shorter less than a million. An alert then fires for 10 digits with any threat, 9 digits with at least 3, 8 with at least 5, or 10 threats at any cost. The repository has no licence, so here is the shape in our own words:

```python
# Pseudocode in our words, not the author's code.
def notify(worst_case_usd, severe_threats):
    digits = len(str(int(worst_case_usd)))
    return (digits >= 10 and severe_threats >= 1
            or digits == 9 and severe_threats >= 3
            or digits == 8 and severe_threats >= 5
            or severe_threats >= 10)
```

Written like that, the problem is visible. These rules are deterministic, so a SQL `CASE` gives the exact answer for free, and calling a model at temperature 1 adds cost and randomness. The author's own essay recommends 0.1 to 0.3 for risk work. Digit counting is a sensible patch for prompts that must contain large numbers; no test shows it beats a direct comparison.

**What reading the code turns up.** We read it and did not run it:

- `IFNULL(0, speed)` has its arguments swapped, so it always returns 0. Every wind report is then graded minor, and wind can never count as a severe threat.
- The similar-county query compares a county name with the literal text `'LOWER(CAZALL)'`, so as written it returns no rows.
- The "abnormal activity" alert compares 30 days of activity with a **five-year yearly average**, where the writeup describes a 75-year baseline.

**Assessment.** The judges praised "a clear actionable goal and a measurable impact". A named buyer and a readable chain of five functions carried it. Two ideas transfer well: write the FALSE conditions as carefully as the TRUE ones, which also fights alert fatigue, and store each prompt beside its output as an audit trail. The rest is a warning. Both bugs return plausible-looking tables without an error, and one test county with a known windstorm would expose the first. Set against TriLink's triage gate, the difference is what the boolean is asked: TriLink's needs reading, CLARIS's needs arithmetic, and only the first is a job for a language model.

## 10. The other 262 projects, grouped

![The long tail: 273 published writeups, 11 paid, the other 262 grouped by theme](/imgs/blogs/kaggle-bigquery-ai-hackathon-winners-8.webp)

The writeups tab holds 273 published projects (enumerated through Kaggle's search API; the competition counts 276 submissions). With 262 non-winners, one sentence each would be a phone book, so here they are grouped by our reading of each title and subtitle, with counts that sum to 262; all are on the [writeups tab](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups).

- **Marketing, retail, e-commerce, recommendations and HR (53).** Personalised emails, product search, review mining, CV-to-job matching.
- **Document question answering and enterprise knowledge search (35).** PDF and knowledge-base RAG in SQL, Grid Incident RAG's shape.
- **Research, patents, media and culture (29).** ArXiv and literature assistants, three more patent search tools, news and lyrics search; the unpaid Semantic Song Finder sits here.
- **Forecasting, classifiers and other classic-ML framings (28).** House prices, sales forecasts, income classifiers: framings where, judging by the titles, the brief's LLM functions play a small part.
- **Finance, legal, insurance and compliance (24)** and **climate, disaster, cities and public sector (24).** Contract and SEC-filing analysis, fraud flags, NYC 311 hotspots, wildfire and storm alerts.
- **Healthcare and life sciences (22).** Clinical-note search, trial matching, medical summarisation.
- **Analytics copilots, text-to-SQL, data and DevOps tooling (22).** Natural-language-to-SQL and dashboard bots; the unpaid QualityNexus (multimodal DevOps quality) sits here.
- **Customer support and helpdesk (20).** Ticket triage and similar-case search, TriLink's first lane without the other four.
- **Other or placeholder titles (5).** Two are untitled "New Writeup" entries.

The winners' themes were crowded; what lifted an entry out of the crowd was the rubric work of section 2, not the theme.

### The two unpaid commendations

**QualityNexus** (Heting Li) puts a release-health view of Kubernetes in one warehouse: about 300,000 GitHub events, 9,000 Stack Overflow questions, 52 blog PDFs, two audio files and five chart images. `VECTOR_SEARCH` grounds troubleshooting answers in 6 documents plus 6 GitHub rows, and two forecasting functions project issue counts. Its best idea is quiet: the natural-language-to-SQL assistant **logs every question, query and summary to a table**, so good queries become reusable assets. It reports no quality metric. See the [repository](https://github.com/yimolasa0826/QualityNexus-by-BigQuery) and [Medium post](https://medium.com/@jack_liheting/qualitynexus-multimodal-devops-quality-built-on-bigquery-2867e7beb57d).

**Semantic Song Finder** (Chiedu Onwuemene) helps a church music director search 160 songs by sermon theme. It embeds each of 3,177 lyric **lines**, fetches the 400 nearest lines, and keeps the best line per song, which doubles as the explanation. Its [repository](https://github.com/chiman24/bigquery-ai-kaggle) also holds something none of the three 1st places has, a graded retrieval test, which the writeup never mentions:

| Theme | NDCG@5 | MRR@5 |
| --- | --- | --- |
| God's goodness | 0.613 | 1.0 |
| Love | 1.000 | 1.0 |
| Name above all names | 0.575 | 0.5 |
| Mean | 0.729 | 0.833 |

It is 15 hand labels, and the ideal ranking counts only songs that were retrieved, which flatters the score. Still, an afternoon of labelling gave a hobby project better evidence than most paid entries. Indexing small units and rolling up to the parent is the technique to keep.

## 11. What the code says that the writeups do not

For eight of the eleven entries we went below the writeup, into code, notebooks or screenshots. (The AI Patent Analyst, ESG Insights and ReDrugAI sections rest on their writeups, so their absence here is not a clean bill of health.) Auto-Updating Documentation held up; the other seven each had at least one gap worth knowing. A fair caveat first: these are six-week prototypes, and publishing code is what makes this table possible.

| Team | The writeup says | The artifact shows |
| --- | --- | --- |
| TriLink | 370 of about 960 weekly calls get a follow-up | 37 emails from 96 calls, times ten |
| TriLink | Customers at high churn risk | The filter uses the probability of the predicted class, often "stays" |
| SpeakAura | Repetitions detected; fluency forecast | 0 repetitions on a repeating sentence; forecast shows "nan%" |
| OncOmix | "Thousands" of abstracts; ERBB2 and BRCA1/2 high impact | 300 fetched; those markers score lowest on impact |
| Grid Incident RAG | 39.57 USD project cost; 100% faithful | 33.94 spent plus a monthly forecast; the judge never saw the context |
| Causal RAG | Cost of goods up 1.7% | Its share of revenue fell 1.70 points; the cost rose 1.19% |
| Patent Intelligence | 58.3% of keyword results unique | 97.2% with the right denominator |
| CLARIS | Storm alerts against a 75-year baseline | A five-year baseline; wind reports always graded minor |

Three patterns repeat. **Silent failure:** a missing photo, a filtered neighbour or a swapped argument returns fewer or duller rows, never an error. SQL plus an LLM hides mistakes well, because both halves always return something. **The wrong base:** several gaps are sound arithmetic on the wrong total or the wrong class. **A model grading itself:** Grid Incident RAG's judge is the same model that wrote the answers, and TriLink counts its own "no visit" label as a saving.

None of it changed a prize that we can see. The host re-ran the winners to confirm that they work, and nothing in the published process describes checking whether the numbers mean what the text says. As an entrant, that tells you where points are. As a reader who wants to reuse a pattern, it tells you to look at the output tables first.

## 12. What did not work

Across the 11 writeups, with who reported it:

- **In-warehouse embedding at millions of rows** (Patent Intelligence): about 15 days projected, against 6.5 GPU hours offline.
- **Vector index on Standard edition** (Patent Intelligence): the index was built to 100% coverage but could not be used at query time, which needs the Enterprise tiers. Month partitions did the pruning instead.
- **`LIMIT`/`OFFSET` paging without `ORDER BY`** (Patent Intelligence): duplicated rows; fixed with `ROW_NUMBER()`.
- **Mixing embedding models of the same dimension** (Grid Incident RAG): "nonsensical results". No numbers were given, but the rule is safe: matching dimensions do not mean matching spaces.
- **Long context as a substitute for retrieval** (Causal RAG): Gemini 2.5 Pro returned internal errors when fed eight annual reports at once.
- **`AI.GENERATE_TABLE` on long, messy documents** (Grid Incident RAG): one conversational reply crashed the whole query; delimited text with NULL-safe parsing replaced it.
- **Scanned PDFs** (Grid Incident RAG): 23 of 153 reports failed layout parsing, and the OCR retry returned NULL.
- **Speech recognition for disfluencies** (SpeakAura, in its survey): models trained for clean transcripts drop what the product needs to count.
- **Whole-document rewrites** (Auto-Updating Documentation): the model sometimes returned a summary of the message instead of the updated document.

## 13. Lessons that transfer

1. **The rubric is the leaderboard; read it literally.** 30 of 110 points are artifacts and forms. The host named missing artifacts as the most common reason good entries lost ([612730](https://www.kaggle.com/competitions/bigquery-ai-hackathon/discussion/612730)).
2. **Design for replication.** Every winner was re-run. Ship the data, the DDL and setup notebooks, as TriLink did, so a stranger can rebuild your tables.
3. **Breadth, attached to people, beats depth on one function.** The three 1st places were the broadest builds in their categories, and each tied its functions to a named user and job.
4. **Put a number on impact, and label it as an estimate.** Nearly every judges' note mentions ROI, time or cost.
5. **Measure quality anyway.** ReDrugAI's recall and Grid Incident RAG's judged test did not win their categories, but they are the claims a reader can check.
6. **Know the product's scaling edges.** In-warehouse embedding speed decided one architecture outright.
7. **Check one row by hand at every step.** One predicted label, one counted sentence or one windy county would have exposed the main bugs in section 11.
8. **Give deterministic work to SQL and reading to the model.** Thresholds, digit counts and denominators belong in a `CASE`.

The next post in this track, on the Gemini vibe-coding sprints and course capstones, shrinks the build window to 48 hours. The [vector database post](/blog/machine-learning/ai-agent/vector-database) covers the indexes these teams reached for.

## 14. References

Places come from the host's winners thread; the host published no rubric scores.

**Competition**

- [Overview](https://www.kaggle.com/competitions/bigquery-ai-hackathon)
- [Evaluation](https://www.kaggle.com/competitions/bigquery-ai-hackathon/overview/evaluation)
- [Winners and judging process](https://www.kaggle.com/competitions/bigquery-ai-hackathon/discussion/612730)
- [Judging delay](https://www.kaggle.com/competitions/bigquery-ai-hackathon/discussion/610964)
- [All 273 published writeups](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| GenAI 1st | TriLink (David Babu) | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/trilink-architecting-the-ai-native-digital-service) | [repo](https://github.com/hazardscarn/TriLink/tree/main) · [actions notebook](https://github.com/hazardscarn/TriLink/blob/5fbf7fd436231f3e211fcd958702bff9e67b9cc8/trilink_notebooks/bigquery_actions.ipynb) | [video](https://youtu.be/xmQJxaG4Lyc) |
| GenAI 2nd | The AI Patent Analyst (Veysel Serifoglu) | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/the-ai-patent-analyst) | [repo](https://github.com/veyselserifoglu/bq-ai-patent-analyst) · [notebook](https://www.kaggle.com/code/fissalalsharef/bigquery-ai-the-patent-analyst-project) | [app](https://patent-search-analytics.streamlit.app/) · [video](https://youtu.be/6WVi1cdd5fw) |
| GenAI 3rd | ESG Insights Agent (intellitrend) | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/new-writeup-1757758945521) | [notebook](https://github.com/intellitrend-global/google_hackathon_bq_ai/blob/main/process_reports.ipynb) | [company blog](https://intellitrend.co.uk/transforming-corporate-reporting-with-google-cloud-ai/) |
| Vector 1st | SpeakAura AI | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/ai-powered-speech-therapy-for-stammering-speakaura) | `hariprasath0622/speak-aura-ai` (404 on 2026-12-25) | [Medium](https://medium.com/@hariprasath0622/speakaura-ai-revolutionizing-speech-therapy-with-ai-8cd2484a5b02) |
| Vector 2nd | ReDrugAI | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/redrugai0421) | [repo](https://github.com/catmei/ReDrugAI) | [Medium](https://medium.com/@quantcat666/redrugai-repurposing-existing-drugs-as-new-treatments-with-google-bigquery-ai-ae0e5c256516) |
| Vector 3rd | Causal RAG (laoyu84) | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/causal-rag) | [repo](https://github.com/Laoyu84/bq_causal_rag) · [agent source](https://github.com/Laoyu84/bq_causal_rag/blob/fca5ba5efded2952b7ee6244517591d9a1210f78/causal_rag.py#L125-L151) | [video](https://youtu.be/C3GfcaQYhoo) |
| Multimodal 1st | OncOmix AI (MASHUP) | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/oncomix-ai) | [repo](https://github.com/sharath6umich/OncOmix-AI-BigQuery.git) · [notebook](https://github.com/sharath6umich/OncOmix-AI-BigQuery/blob/d64a3b412496a9847ff09db9d5597a63a7ed8000/oncomix-ai.ipynb) | [Medium](https://medium.com/@mayakalyan08/oncomix-ai-bigquery-powered-multimodal-insights-for-personalized-oncology-research-and-care-d579b849ec9b) · [video](https://youtu.be/VzOfrgzVV80) |
| Multimodal 2nd | Grid Incident RAG (Reza Madani) | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/grid-incident-rag) | [repo](https://github.com/srmadani/Grid-Incident-Rag) · [SQL walkthrough](https://github.com/srmadani/Grid-Incident-Rag/blob/a1a95137bc1ec9bb15674a2b7a17e67adf6216a7/detailed_readme.md?plain=1#L1129-L1155) | [Medium](https://medium.com/@seyyedreza.madani/turning-153-wildfire-pdfs-into-answers-a-sql-only-rag-system-88ca9982a5fe) |
| Multimodal 3rd | Auto-Updating Documentation (Moskvin, Bridges) | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/auto-updating-documentation) | [repo](https://github.com/jacobbridges/kaggle-bigquery-ai-2025-public) · [stage 4 SQL](https://github.com/jacobbridges/kaggle-bigquery-ai-2025-public/blob/d4ed498f070fc2c7eb9c989248576c90538b321f/queries/04-multiple-documents.sql#L120-L149) | [video](https://www.youtube.com/watch?v=qNa2ULGu_PE) |
| Honorable | Patent Intelligence (sl02) | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/patent-intelligence-semantic-search-for-innovation) | [notebook](https://www.kaggle.com/code/laxmsun/patent-intelligence-semantic-search-for-innovatio?scriptVersionId=262939955); `sl2902/patent_art` (404 on 2026-12-25) | [Medium](https://medium.com/@laxmsun_33290/patent-intelligence-semantic-search-for-innovation-discovery-bd526f3891d1) |
| Honorable | CLARIS (Tiyab K.) | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/county-level-augmented-risk-intelligence-system-cl) | [notebook](https://www.kaggle.com/code/tiyabk/county-level-augmented-risk-intelligence-system) · [repo](https://github.com/ktiyab/CLARIS) | [essay 1](https://ktiyab.substack.com/p/pattern-matching-at-scale-with-bigquerys) · [essay 2](https://ktiyab.substack.com/p/pattern-matching-at-scale-with-bigquerys-617) |
| Unpaid | QualityNexus (Heting Li) | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/qualitynexusmultimodal-devops-quality) | [repo](https://github.com/yimolasa0826/QualityNexus-by-BigQuery) | [Medium](https://medium.com/@jack_liheting/qualitynexus-multimodal-devops-quality-built-on-bigquery-2867e7beb57d) |
| Unpaid | Semantic Song Finder (Chiedu Onwuemene) | [writeup](https://www.kaggle.com/competitions/bigquery-ai-hackathon/writeups/semantic-song-finder) | [repo](https://github.com/chiman24/bigquery-ai-kaggle) | none found |

**Documentation and data sources**

- [`ML.EXPLAIN_PREDICT` reference](https://docs.cloud.google.com/bigquery/docs/reference/standard-sql/bigqueryml-syntax-explain-predict)
- [CPUC wildfire staff investigations](https://www.cpuc.ca.gov/industries-and-topics/wildfires/wildfires-staff-investigations)

**Related posts on this blog**

- [gpt-oss red-teaming challenge](/blog/machine-learning/learn-from-kaggle/kaggle-gpt-oss-red-teaming-challenge-findings)
- [Gemma impact hackathons](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-impact-hackathons-winners)
- [OpenAI to Z](/blog/machine-learning/learn-from-kaggle/kaggle-openai-to-z-challenge-winners)
- [Tunix hack](/blog/machine-learning/learn-from-kaggle/kaggle-tunix-hack-reasoning-winners)
- [Early Gemma and Gemini hackathons](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-gemini-early-hackathons-winners)
- [Measuring AGI](/blog/machine-learning/learn-from-kaggle/kaggle-measuring-agi-cognitive-abilities-winners)
- [Building an effective RAG system](/blog/machine-learning/large-language-model/how-to-build-effective-rag-system)
- [Graph RAG guide](/blog/machine-learning/large-language-model/graph-rag-complete-guide-with-case-studies)
- [Advanced RAG for financial documents](/blog/machine-learning/ai-agent/advanced-rag-financial-documents)
- [Vector databases](/blog/machine-learning/ai-agent/vector-database)
- [Geometry of embeddings](/blog/machine-learning/mathematics/vectors-dot-products-and-the-geometry-of-embeddings)
- [LLM-as-a-judge failure modes](/blog/paper-reading/ai-interpretability/one-token-to-fool-llm-as-a-judge)
