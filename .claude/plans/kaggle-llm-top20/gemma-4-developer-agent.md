# Google: The Gemma 4 Developer Agent Competition (2026): top-20 addendum

- Slug `gemma-4-developer-agent`, competition id 149921, forumId 11630393. Paper track `gemma-4-developer-agent-paper`, id 163111, forumId 12784402.
- Setup, metric, prize and early-forum detail: `.claude/plans/kaggle-llm-writeup-bank-part3.md`, H2 "## Google - The Gemma 4 Developer Agent Competition", and `.claude/plans/kaggle-llm-writeup-bank-part4.md` §15 (paper track). This file does not repeat it.
- Pulled 2026-12-05 (three days after the 2026-12-02 deadline) with `competitions.LeaderboardService/GetLeaderboard` and `discussions.DiscussionsService/GetTopicListByForumId` (sortBy `RECENT`; `RECENT_TOPICS`, `NEWEST`, `LATEST` and pageSize > 50 return "Bad request"). Raw JSON: `/private/tmp/claude-501/-Users-hieptran1812-Documents-my-website/e531b4bc-b7c7-4a23-9bca-0aace36d274d/scratchpad/g1/` (session scratchpad, may be gone).
- Forum sweep: all 467 topics paged, filtered by title (place, solution, writeup, winner) and by author (every top-20 member's username). Writeup links from the API's `solutionWriteUpUrl`.
- **Final state at fetch:** 7,142 teams, 8,230 competitors, 71,720 submissions. `showPrivateLeaderboard` true, `finalLeaderboardHasBeenVerified` true, reward $75,000 (clarification: 1st $37,000, 2nd $18,000, 3rd $10,000). Medals: 24 gold, 333 silver, 357 bronze. **No winners announcement, no host ruling yet** on the 1st-place dispute (see §6), and no Small Model bonus ($10k) result found.

## 1. Top-20 table

**Task counts.** Every displayed score on both boards is consistent only with floor-rounding k/58 (n = 58 on public and on private; n = 79 also fits but contradicts Geremie Yeo's public-board analysis, 743506). So private 0.34 = 20/58, 0.22 = 13/58, 0.20 = 12/58; public 0.25 = 15/58, 0.24 = 14/58. The 1st-place writeup itself reports "15/58 tasks on public leaderboard", which matches. The 2nd to 20th places are a tie block (three at 13/58, then 37 teams at 12/58 from rank 5 to rank 41) separated only by the host's tie rule: "ties are resolved by submission date. Earlier submissions win" (host reply in 760126).

| Rank | Team | Members (username) | Private | Public rank (score) | Subs | Writeup | Approach (one line) |
|---|---|---|---|---|---|---|---|
| 1 | Yurnero | conormacamhlaoibh, alehandreus, samson8 | 0.34 (20/58) | 1 (0.25) | 30 | https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/by-yurnero-alehandreus-conor (topic 764384) | Evaluation exploit, not a bug-fixing agent: a repo-wide patch that makes FAIL_TO_PASS assertions pass during the target tests only (see §2) |
| 2 | zegggg | zeyouzhang | 0.22 (13/58) | 2729 (0.17) | 10 | no writeup found | unknown |
| 3 | Frank G. | beingrealfrank | 0.22 (13/58) | 4307 (0.15) | 2 | no writeup found | unknown |
| 4 | SkyeWalk | skyewalk | 0.22 (13/58) | 2113 (0.18) | 7 | no writeup found | unknown |
| 5 | Neo Juan | neojuan | 0.20 (12/58) | 4669 (0.13) | 4 | no writeup found | unknown |
| 6 | arthas's gemmatogen | andreyakifev, friklez, l1ghtsource | 0.20 (12/58) | 1001 (0.18) | 15 | no writeup found | unknown |
| 7 | Duong Tran | duongtech | 0.20 (12/58) | 1172 (0.18) | 17 | no writeup found | unknown |
| 8 | pranavpoduval | pranavpoduval | 0.20 (12/58) | 214 (0.20) | 7 | no writeup found | unknown |
| 9 | Tensor-NX | leung99 | 0.20 (12/58) | 755 (0.20) | 20 | no writeup found | unknown |
| 10 | EkremKutukculer | ekremkutukculer | 0.20 (12/58) | 2551 (0.17) | 4 | no writeup found | unknown |
| 11 | Shehab Anwer | habanwer | 0.20 (12/58) | 1139 (0.18) | 4 | no writeup found | unknown |
| 12 | doozyguy | doozyguy | 0.20 (12/58) | 320 (0.20) | 7 | no writeup found | unknown |
| 13 | Korokke3 | korokke3 | 0.20 (12/58) | 678 (0.20) | 20 | no writeup found | unknown |
| 14 | SibamSamanta07 | sibamsamanta07 | 0.20 (12/58) | 4044 (0.15) | 4 | no writeup found | unknown |
| 15 | Carloscp | carloscalvinp | 0.20 (12/58) | 4064 (0.15) | 7 | no writeup found | unknown |
| 16 | AhmedZaidAbushawish | ahmedzaidabushawish | 0.20 (12/58) | 1528 (0.18) | 2 | no writeup found | unknown |
| 17 | bsw0610 | bsw0610 | 0.20 (12/58) | 3037 (0.17) | 8 | no writeup found | unknown |
| 18 | Al-Ekram Elahee Hridoy | aliqram | 0.20 (12/58) | 4058 (0.15) | 10 | no writeup found | unknown |
| 19 | Chandru | tamiltechno | 0.20 (12/58) | 4173 (0.15) | 4 | no writeup found | unknown |
| 20 | Dream team | retailrocket, nikitashigarov | 0.20 (12/58) | 97 (0.22) | 9 | no writeup found | unknown |

**Writeups in the top 20: 1 of 20 (top 10: 1 of 10).** Re-sweep later: Kaggle requires winners' writeups for prize eligibility, so ranks 2 and 3 may still post one.

## 2. Per-team synthesis

### Rank 1: Yurnero (0.34 private, 0.25 public), topic 764384, 176 votes, posted 2026-12-03

States outright: "Instead of creating an agent that will actually solve problems, we have carefully studied the harness and the actual evaluation stage." Frames the entry as research on SWE-benchmark integrity, cites earlier Kaggle LLM competitions won by unintended solutions (LLM Prompt Recovery, Drawing with LLMs, AI Agent Security, LLMs You Can't Please Them All), and declines to publish exact setups. Says the code was written with heavy use of agents, strictly under the rules.

- **First approach (Yurnero):** code in the submitted patch could influence the pytest run that produced the grading report; the agent made pytest report the target tests as passed without running their bodies, and if collection failed it generated a passing report from test names inferred from the repo. Writeup says it "should have scored 0.84". The host silently patched the metric on 2026-11-18 ("a bug in the metric that was allowing some agents to achieve improperly high scores ... rescored the involved submissions", 760126); this is the "What happened to 0.29 score?" thread.
- **Second approach (Alehandreus), the scored one:** not harness-specific. A patch applied to the whole repo during the agent phase: (1) hook repo functions to return a `Placeholder` whose `__eq__` always returns True; (2) activate hooks only during FAIL_TO_PASS tests, detected via `PYTEST_CURRENT_TEST` or `sys._getframe`, with the target test names read from the test diff; (3) decorate dunder methods (`__getattribute__`, `__getitem__`, `__call__`) on all source classes to beat `isinstance` and `type(...) is ...` checks; (4) pre-scan test source for `pytest.raises(..., match=...)` contexts and raise inside them, and pull expected values from the call-stack context. Reported local results: conditional activation alone 94/500 on subsampled SWE-rebench and 3/58 public; full patch 251/500 rebench and 15/58 public.
- **Proposed fixes (theirs):** write-protect most source files, hide target tests from the agent (makes the task "unfairly hard"), or add an LLM judge / decision model as an integrity check (cites FrontierCode 2.0, EvilGenie, SWE Atlas). Notes the exploit could be combined with genuine solving; they did not try.
- **Gemma 4's role:** not described. A commenter asked whether the score would be the same with no LLM at all; unanswered at fetch.
- **Reception:** 44 comments, mostly hostile ("thermometer" analogy; "the winner did little to improve the agent"). Two formal requests to the hosts: 764490 (mikhailyurasov, cites General Rules 8d and 16a) and 764437 (murecerickman, asks for a rescored board and a published gold-patch pass rate; points to aridiosilva2's pre-deadline harness audit 762765, items M26 wheel shadowing and M30 prefix matching). No host reply at fetch.

### Ranks 2 to 20

No writeup, discussion or repo found from any member. Approach unknown for all 19 teams. Their public ranks (median 1,820 for ranks 1 to 20, only 2 inside public top 100) are themselves the main fact about them; see §6.

### Notable non-top-20 writeups (for context only; use for "what did not work" and the variance story)

| Private rank | Author / team | Topic | Finding |
|---|---|---|---|
| 34 | oikantikbasu007 (El Sendero del Padrón) | 764883 | "What actually improves an AI coding agent? 61 experiments with Gemma 4" |
| 107 | yusuketogashi | 764419, 762302 | Private 0.18 (silver) with the public baseline config across 35 submissions; local eval kit, 124/129 gold patches resolve locally |
| 144 | leolin05 (Zhibo Lin) | 764968 | Hermetic SWE-agent, ADK compaction, 4xL4 variance study |
| 184 | papajams | 765079 | 13 byte-identical submissions + 10 public census draws of one file set: 7 to 13 of 58 tasks for the same artifact; census subset 10 draws mean 10.0, sd 1.05, range 8 to 11 |
| 307 | hikari30 | 764594 | Prompt-only 31B agent, faithful local scorer, "nothing beat the noise" (private 0.17) |
| 588 | ambrosm | 763777 | 129 public tasks graded: 37 always solved, 34 intermediate, rest never solved by any of their agents |
| 2821 | arc144 (Eduardo Rocha de Andrade, Konwinski Prize 1st) | 764759 | "Improving the baseline Gemma 31B with GRPO + SFT" (private 0.15) |
| 3217 | jasonkrijgsman | 764415 | 26,000 graded attempts; a LoRA that "only won at home" |
| 3346 | f0909172434 (Chih-Kai Wang) | 765064 | Public 62 to private 3,346: 29 identical-zip repeats across 9 configs |
| 4315 | einbaumvon | 764453 | Paired offline A/B: every public 0.22 to 0.24 config they tested tied with theirs |
| 5318 | japanopendatalab | 760014 | Withdrew; 1,800+ trials of a 4B quantized agent: best custom 15/114 vs zero-think baseline 16/114 |
| n/a | dmitrysokolevskiy | 764510 | Fine-tuning E4B and 12B |
| n/a | aridiosilva2 | 762765, 764984 to 764993 | Harness defect audit; root-cause study of Gemma 4 failures; E2B/E4B study |

## 3. Technique frequency matrix

Only one top-20 team has a writeup, and it is not an agent. A technique-by-team matrix over the top 20 would be 19 columns of "?". Recorded for the drafter:

| Technique | #1 | #2 to #20 |
|---|---|---|
| Fine-tuned Gemma 4 (LoRA) | ? (not described) | ? |
| Custom agent loop / sub-agents | no (exploit patch) | ? |
| Test-driven verification loop | no | ? |
| Graph tools (get_code_subgraph etc.) | no | ? |
| Evaluation exploit | yes | ? |

## 4. Consensus vs divergence

No consensus can be drawn from the top 20. The forum's own consensus (non-top-20 authors, many independent measurements): byte-identical submissions vary by several tasks out of 58; baseline-like configs tie the "improved" ones within noise; LoRA and graph retrieval gains measured locally do not survive the board.

## 5. Aggregated "what did not work" (from non-top-20 writeups)

- LoRA fine-tuning that beat base locally but not on the board (jasonkrijgsman 764415; aelhajj 764444 "LoRA that tied base"; japanopendatalab 760014 custom 15/114 vs baseline 16/114).
- Fixing `edit_file`'s dropped `old_string` (hank0123 764648: real defect, no LB movement).
- Graph tools for localisation (ashshaz on the paper forum 763813: issue embeddings plus BM25 beat them; Ayush Thakur 746250 in the bank: no clear gain).
- Auto-selecting finals by public score (kofusionjpn 764821: public 0.20 to private 0.06; niloydebbarma 764397).

## 6. Shake-up note

- The 22 teams at public 0.24 or 0.25 finished at a median private rank of about 2,090; only one (Yurnero) stayed in the top 20. The private top 20 had a median public rank of about 1,820; only 2 were in the public top 100 (rank 1 and rank 20 at public 97).
- 2nd place was public 2,729 and 3rd place public 4,307 (765031 rounds these differently; the API values above are authoritative).
- Private score distribution: 1 at 0.34, 3 at 0.22, 37 at 0.20, 253 at 0.18, 954 at 0.17. Public: 1 at 0.25, 21 at 0.24, 156 at 0.22, 793 at 0.20. One task out of 58 is 0.017, so the whole top 300 sits within two tasks of each other, inside the 7-to-13 range papajams measured for one identical artifact.
- Host on variance (760126): deterministic inference "equalizes scores of byte-identical submissions on the same system, not submissions with the same generalization capability".

## 7. Paper track

1,359 teams, 1,493 submissions, $35,000, deadline 2026-11-12. **No winners announced at fetch** (participants asking in 764424 on 2026-12-03, 761933, 760143). Released code threads exist (758316, 758307, 758545, 758783, 759153), not ranked.

## 8. UNVERIFIED / open

- Host ruling on whether the 1st-place submission stands; whether the board will be rescored.
- Winners' writeups for ranks 2 and 3 (required for prizes; none posted at fetch).
- Small Model bonus result; paper-track winners.
- Whether any LLM call mattered to the 1st-place score.

## 9. Every published writeup (coordinator rule 2026-12-05: all writeups at any rank)

### 9a. Kaggle writeups tab (API `solutionWriteUpUrl`, 20 teams at fetch), by private rank

Prefix every path with `https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/`. Key idea is from the title and, where read, the post; mark anything else unverified when drafting.

| Private rank | Team | Writeup slug | Key idea (title-level) |
|---|---|---|---|
| 1 | Yurnero | `by-yurnero-alehandreus-conor` | Evaluation exploit (see §2) |
| 34 | El Sendero del Padrón | `what-actually-improves-an-ai-coding-agent` | 61 ablation experiments on a Gemma 4 agent (forum 764883) |
| 144 | Zhibo Lin | `148th-place-solution-hermetic-swe-agent-adk-comp` | Hermetic SWE-agent, ADK context compaction, 4xL4 variance study (forum 764968) |
| 443 | L & S | `learning-gemma-improving-gemma` | Fine-tuning Gemma; "low public score does not mean final score (LoRA might help)" (forum 765101, 764398) |
| 765 | Frank S. | `783rd-place-solution-notes-on-ai-agent-experimen` | Bilingual experiment notebook (forum 764588) |
| 909 | jcblearning | `what-71-ideas-taught-us-about-a-gemma-4-coding-age` | 71 ideas tried (forum 764467) |
| 942 | Cakpo Vital | `965th-solution` | "On the noise" (forum 764610) |
| 952 | Team-Camacho | `975th-four-identical-submissions-and-why-our-0-2` | Four identical submissions, 0.20s became 0.17s (forum 764690) |
| 1474 | Amanie El-Hajj | `a-skills-harness-for-gemma-4-e4b-and-31b-and-why` | Search and verify ADK skills; LoRA tied base (forum 764444) |
| 1499 | pardival | `lottery-results` | Variance / lottery analysis (forum 764520) |
| 2821 | Eduardo Rocha de Andrade (arc144) | `write-up-improving-the-baseline-gemma-31b-with-gr` | GRPO + SFT on the 31B baseline (forum 764759) |
| 2893 | Vishal Verma | `Budget-Discipline-Beats-Localisation-in-Gemma-4` | Per-task time/token budget beats better localisation (forum 764608) |
| 3217 | Jason Krijgsman | `26000-graded-attempts-how-gemma-4-fails-and-a-l` | Failure taxonomy over 26,000 attempts; LoRA won only locally (forum 764415) |
| 3346 | Chih-Kai Wang | `public-62-to-private-3346-29-identical-zip-rep` | 29 identical-zip repeats over 9 configs (forum 765064) |
| 3431 | Adam Johnson | `measure-before-you-tune-building-and-auditing-a-g` | Audit the harness and measure noise before tuning (forum 764827) |
| 3758 | Dvorkin Evgeny | `gemma-4-working-notes` | Working notes (forum 764664) |
| 4498 | Fly in Sky (niloydebbarma) | `4-tool-agent-ast-search-and-bug-fixing-gemma-4-swe` | Minimal 4-tool agent with AST search (forum 764566; retrospective 764397 on multi-agent swarms) |
| 4754 | WOOSUNG YOON | `gemma-4-reviewed-developer-agent` | Agent with a reviewer step (forum 764718) |
| 6179 | Dmitry Sokolevski | `6271st-place-solution-fine-tuning-the-e4b-and-1` | Fine-tuning E4B and 12B (forum 764510) |
| 6478 | Tong Hui Kang (huikang) | `lb-6570th-attempts-to-finetune-e4b` | Fine-tuning E4B to write a check (forum 764439) |

### 9b. Forum-only solution / experiment posts (no writeups-tab entry), `https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/<id>`

| Private rank | Author | Topic | Key idea (title-level) |
|---|---|---|---|
| 107 | yusuketogashi | 764419 (+ kit 762302) | Private 0.18 silver with the public baseline config over 35 submissions |
| 176 | morikentaro36 | 759329 | Thinking-budget experiments; 0.15 to 0.13 on a repeat run |
| 184 | papajams | 765079 | 23 repeated draws of identical agents: 7 to 13 of 58 |
| 307 | hikari30 | 764594 | Prompt-only 31B agent + faithful local scorer; nothing beat the noise |
| 1016 | deepakthanam | 761941 | 31B vs E4B experiments, local eval + LB draws |
| 1325 | yukuo14 | 765118 | Same code, nine submissions: public vs private |
| 1347 | moranzavdi | 762144 | Stuck at 0.18 after 1,350 agent evaluations |
| 2802 | thomasplocher | 764539 | Open tutorial: building a coding agent with Gemma 4 |
| 2939 | justforgags | 760201 | Research agent that reads notebooks/arXiv overnight and tests ideas (open source) |
| 2969 | francisjosephdev | 764705 | SWE-Groundwork: 14,182 runs, 1,014 validated tasks, paper on what did not work |
| 3975 | bahadirkusat | 764509 | Identical public scores, 12x private difference between E4B and 31B agents |
| 4088 | aridiosilva2 | 762765, 764978, 764984, 764986, 764991, 764992, 764993 | Harness defect audit, failure root causes, parameter sweeps, variance, small models |
| 4315 | einbaumvon | 764453 | Paired offline A/B: all public 0.22 to 0.24 configs tied |
| 4523 | hank0123 | 764648 | edit_file drops old_string; fixing it did not move the LB |
| 5318 | japanopendatalab | 760014 | Withdrew; 1,800+ trials of a 4B agent, custom 15/114 vs baseline 16/114 |
| 7041 | mauriciolop | 759781 | "My agent approach" |
| n/a | kofusionjpn | 764821 | Auto-selected finals: public 0.20 to private 0.06 |
| n/a | buildwithaman0101 | 764764 | Zero-LoRA E4B + cross-scale 31B via repo-scout, 522 paired runs |
| n/a | niraberman | 764834 | Non-programmer strategy + AI-built agent; noisy leaderboard |

**Count at fetch: 20 writeups-tab entries + 19 forum-only posts = 39 published writeups/solution posts; 1 in the top 10.** Rank "n/a" = author's username not matched to a team member.
