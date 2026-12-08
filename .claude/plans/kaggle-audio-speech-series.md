# Learn from Kaggle: Audio and Speech Competitions (from whale calls to soundscapes)

**Subcategory:** `learn-from-kaggle` (EXISTING folder, renders "Learn from Kaggle")
**Path:** `content/blog/machine-learning/learn-from-kaggle/<slug>.md`
**frontmatter:** `category: "machine-learning"` · `subcategory: "Learn from Kaggle"` · tags include `kaggle`, `audio`, `learn-from-kaggle`, `competition` (+ `speech` / `bioacoustics` per track)
**Size:** **24 posts, 5 tracks (A to E) + capstone. Wave 0 builds the writeup banks; Waves 1 to 4 draft 6 posts each.** **STATUS 2026-12-08: user approved ("tiếp tục phần audio & speech, đảm bảo chi tiết, trực quan, dễ hiểu"); W0 DONE 2026-12-08 (banks part1 0556f945, part2 c299aa3d, part3/3b/3c/3d 6396575e; every writeup has a technique block). W1 DONE 2026-12-08 (6 posts, last 50275ca5, sibling links 8fe23995). W2 DONE 2026-12-08 (6 posts e665817d..91081f97 + sibling links). W3 DONE 2026-12-08 (6 posts 7b3cf657..477d99dc + sibling links). W4 DONE 2026-12-08 (E1-E5 + F1, 8c314f91..22140f94 + sibling links). SERIES COMPLETE 24/24.** User 2026-12-08: "trình bày chi tiết kỹ thuật sử dụng trong từng writeup": every writeup at any rank gets its concrete techniques described (brief item 7). Word limits: competition posts `WORD_MIN=5000 WORD_MAX=7000` (8,500 if more than 25 writeups), technique posts 4,000 to 5,000, A1 and F1 3,500 to 4,500.
**Language:** English (repo convention, verify gate enforces it). Request came in VN: *lên plan series Kaggle audio/speech; đảm bảo giải thích dễ hiểu, figure trực quan, phân tích các writeup tư duy rõ ràng.*
**Skill:** `blog-writer` (ML engine).

### The three user requirements (hard, checked in every post)

1. **Easy to understand.** Every concept climbs the ladder *everyday analogy → picture → mechanism → (only then) formula/code*. A reader who has never opened a spectrogram can follow the post. No term used before it is explained in one plain sentence.
2. **Intuitive figures.** Figures show the sound, not boxes about the sound: redrawn spectrograms with the call highlighted, a 60-second soundscape strip with 5-second windows, label noise drawn on a clip, a pseudo-label round drawn as two spectrograms side by side. ≥ ½ pictorial, box-flow ≤ 2 per post.
3. **Writeup reasoning made explicit.** For each top solution the post reconstructs *how the team thought*, not just what they shipped: what they noticed in the data → what they suspected → the experiment they ran → the CV/LB evidence → the decision. Rendered as a **decision log** (see §Fixed post skeleton). Only steps the writeup actually states; a step the team did not explain is marked "not stated", never invented.

---

## Competition inventory (verified 2026-10-29 via `.claude/scripts/kaggle-api.sh` `GetCompetition` / `ListCompetitions`)

Segment 1 = Featured, 2 = Research, 10 = Community. Teams and prizes are the API's `totalTeams` / `reward`.

| Slug | Title | Deadline | Teams | Prize | Seg |
|---|---|---|---|---|---|
| `whale-detection-challenge` | Marinexplore and Cornell Whale Detection | 2013-04-08 | 245 | $10,000 | 1 |
| `the-icml-2013-whale-challenge-right-whale-redux` | ICML 2013 Whale Challenge, Right Whale Redux | 2013-06-17 | 129 | $500 | 2 |
| `mlsp-2013-birds` | MLSP 2013 Bird Classification | 2013-08-19 | 79 | $1,800 | 2 |
| `multilabel-bird-species-classification-nips2013` | Multi-label Bird Species Classification, NIPS 2013 | 2013-11-24 | 32 | knowledge | 2 |
| `text-normalization-challenge-english-language` | Text Normalization, English | 2017-11-20 | 260 | $25,000 | 2 |
| `text-normalization-challenge-russian-language` | Text Normalization, Russian | 2017-11-20 | 162 | $25,000 | 2 |
| `tensorflow-speech-recognition-challenge` | TensorFlow Speech Recognition Challenge | 2018-01-16 | 1,313 | $25,000 | 1 |
| `freesound-audio-tagging` | Freesound General-Purpose Audio Tagging | 2018-08-01 | 556 | knowledge | 2 |
| `freesound-audio-tagging-2019` | Freesound Audio Tagging 2019 | 2019-06-17 | 880 | $5,000 | 2 |
| `birdsong-recognition` | Cornell Birdcall Identification | 2020-09-15 | 1,390 | $25,000 | 2 |
| `rfcx-species-audio-detection` | Rainforest Connection Species Audio Detection | 2021-02-17 | 1,143 | $15,000 | 2 |
| `birdclef-2021` | BirdCLEF 2021 | 2021-06-01 | 816 | $5,000 | 2 |
| `g2net-gravitational-wave-detection` | G2Net Gravitational Wave Detection | 2021-09-29 | 1,219 | $15,000 | 2 |
| `birdclef-2022` | BirdCLEF 2022 | 2022-05-24 | 801 | $10,000 | 2 |
| `birdclef-2023` | BirdCLEF 2023 | 2023-05-24 | 1,189 | $50,000 | 2 |
| `bengaliai-speech` | Bengali.AI Speech Recognition | 2023-10-17 | 744 | $53,000 | 2 |
| `birdclef-2024` | BirdCLEF 2024 | 2024-06-10 | 974 | $50,000 | 2 |
| `birdclef-2025` | BirdCLEF+ 2025 | 2025-06-05 | 2,031 | $50,000 | 2 |
| `brain-to-text-25` | Brain-to-text '25 | 2026-01-01 | 463 | $9,000 | 10 |
| `birdclef-2026` | BirdCLEF+ 2026 | 2026-06-03 | 4,094 | $50,000 | 2 |

**Excluded on purpose:** the whale *photo* competitions (`humpback-whale-identification`, `happy-whale-and-dolphin`, `noaa-right-whale-recognition`: images, not audio); `deepfake-detection-challenge` (video-led; mentioned in E-track only if a top writeup used the audio track); `g2net-detecting-continuous-gravitational-waves` (folded into the G2Net post as a footnote); ~330 community class competitions (no writeups worth a post). There has **never been a Kaggle TTS competition**; Text Normalization (the TTS front end) is the closest, and A1 says so.

---

## Angle: how Kaggle learned to listen

Read in order, these competitions tell one story: **the field learned to treat sound as a picture, then learned that the picture lies.**

> 2013: hand-crafted spectrogram features + gradient boosting win the whale and bird contests. 2017 to 2019: CNNs on log-mel spectrograms take over (Speech Commands, Freesound), and the fight moves to *noisy labels* (Freesound 2019's curated vs noisy split). 2020 to 2021: Cornell Birdcall and RFCx expose the central problem of bioacoustics: **train on clean single-species recordings, test on messy multi-species soundscapes**, with weak (clip-level) labels. Sound-event-detection heads with attention pooling become standard. 2022 to 2026: BirdCLEF grows from birds to all taxa and adds a **CPU-only, 2-hour-then-90-minute inference budget**, so the winning recipe becomes *big teacher, pseudo-label the unlabeled soundscapes, distil into small fast students, export to ONNX/OpenVINO.* Speech runs a parallel track: keyword spotting (2018) → seq2seq text normalization (2017) → fine-tuning wav2vec2/Whisper-class ASR on out-of-distribution Bengali (2023) → decoding speech from neural signals with LLM rescoring (2025).

Three things in every competition post, without exception:

1. **The task explained by ear, then as ML.** What the audio sounds like, what one training sample and one test sample look like (redrawn spectrograms), what the metric rewards, the compute/time budget. Drawn first, formalised second.
2. **The scorecard and the reasoning behind the winners.** Top 10 with approach family and Source link; ranks 1 to 3 taken apart through their decision logs until a reader could rebuild a baby version; the best contrasting idea from ranks 4 to 10.
3. **Lessons that transfer.** 4 to 6 lessons, each traceable to a sentence in a writeup, plus an "If you enter a competition like this" checklist.

### Honesty rule (hard gate)

- Every rank, team, score, team count, prize, hardware limit, hyperparameter and decision-log step comes from the bank or from the writeup URL it cites. No invented teams, scores or architectures.
- A decision-log row the writeup does not support is written "not stated". Never fill the *why* from general knowledge and present it as the team's reasoning; general explanation goes in the prose, labelled as ours.
- Code is an **illustrative toy**, labelled so, never presented as a team's code. Link the real repo when the bank has one.
- No Kaggle screenshots, writeup images or competition audio. Spectrograms are **redrawn** (Excalidraw, or `chart.py` from a synthetic signal clearly labelled synthetic).
- Recompute every derived number (metric toy examples, percentages, "N of M teams").

---

## Gates

- **Depth rule (user, 2026-12-05): every Learn-from-Kaggle post must be detailed and cover the techniques completely.** Competition and technique posts run **4,000 to 5,000 prose words** (`WORD_MIN=4000 WORD_MAX=5000`); orientation and capstone posts 3,000 to 4,000. Technique completeness: read the writeups of the **top 10** (bank first, then the threads/URLs it cites via `.claude/scripts/kaggle-api.sh`), and give every distinct technique a top-10 team used its own explanation (what it is, why it helped in this game/data, how the team implemented it, what it bought on the leaderboard if reported). Add a **technique matrix figure** (teams as columns, techniques as rows, filled/empty/? cells, "N of M teams with writeups") and a "What did not work" section aggregated across writeups. Teams without writeups stay "no writeup"; no invented methods. **Figures must be intuitive (user, 2026-12-05):** each figure shows the idea, not a list of words: a redrawn board/state, a worked example with real numbers, a before/after, a chart of a real result; a reader should get the point from the picture plus caption in 10 seconds. Box-and-arrow flows max 2 per post; no figure whose boxes only restate the prose; every figure gets a caption that says what to look at. **References complete (user, 2026-12-05):** every scorecard row links its writeup (or says "no writeup"); every repo, paper, notebook and discussion thread used is linked inline at the claim it supports; the post ends with a `## References` section listing all of them (writeups by rank, code repos, papers for the techniques, competition overview/rules page). No bare claims about a team's method without a link. **Every writeup mentioned (user, 2026-12-05):** enumerate ALL published solution writeups of the competition at any rank (Kaggle writeups tab + forum topics with solution/place in the title, via `.claude/scripts/kaggle-api.sh`), not only the top 10/20. Top 10 get full analysis subsections; every other writeup still gets at least one sentence naming its key idea, grouped by approach, plus its link in References. State the count ("N writeups found, all covered").
- ~~(old) **Competition posts (Tracks B, C, D): 3,500 to 4,500 prose words** (`WORD_MIN=3500 WORD_MAX=4500`; the decision logs for three teams plus top-10 synthesis do not fit in 2–3k). **A1, technique posts (Track E) and the capstone: default 2,000 to 3,000.**
- Figures: **≥ 6 floor, target 7** for competition posts, ≥ 5 for 2–3k posts; ≥ ½ pictorial, box-flow ≤ 2. 0 or 1 animated `blog-anim` where motion is the point (a sliding 5-second window over a soundscape, a pseudo-label round, mixup of two spectrograms).
- Verify: `WORD_MIN=<min> WORD_MAX=<max> bash .claude/skills/blog-writer/scripts/verify-post.sh <post.md> <slug> deep-dive` via `post-verifier`.
- No em dash anywhere (no `—`, no spaced ` – `, no ` -- `), figure text included; banks contain dashes, never copy them.
- LaTeX traps: brace-wrap inline math starting with a digit; `\lt ` not bare `<letter`.
- Renderer lives outside the repo (`/Users/hieptran1812/Documents/mcp_excalidraw/scripts/`); count webp files, never trust a green sharpness gate.
- Check the slug is not already on disk before the figure pipeline.
- Cross-link existing posts instead of re-explaining: `audio-generation/representing-sound-waveforms-spectrograms-and-perception`, `audio-generation/the-mathematics-of-audio-signals`, `speech-to-text/ctc-vs-rnnt-vs-attention-asr-alignment`, `speech-to-text/whisper-under-the-hood`, `speech-to-text/training-asr-models`, `learn-from-kaggle/kaggle-llm-competitions-how-they-work`.

### Recurring visual language (define in A1, reuse everywhere)

1. **The sound card.** One redrawn spectrogram of a training sample next to one of a test sample, axes labelled in plain words ("time →", "pitch ↑", "loudness = darkness"), with the target sound circled. Opens every competition post as its first pictorial figure; it makes the train/test gap visible at a glance.
2. **The recipe strip.** Six slots `Front end | Backbone | Head/pooling | Labels | Augment | Inference`, each filled with the winner's choice. Same strip every post, so the reader watches the slots change across years.
3. **The era timeline.** 2013 to 2026, one dot per competition coloured by the winning family (hand features + GBDT · CNN on mel · SED + attention pooling · teacher → pseudo-label → distilled student · pretrained speech model), current competition ringed.
4. **The decision log.** A table per top team: *Observation → Hypothesis → Experiment → Evidence (CV / LB delta) → Decision*. In prose, each row is unpacked into a short paragraph that says why the move was sensible.

### Fixed post skeleton (competition posts)

1. TL;DR box (winner, family, the one lesson) + recipe strip
2. The task by ear (sound card figure; what a sample sounds like, explained for a beginner)
3. What made it hard (the one constraint that decided the competition: domain shift, weak labels, CPU budget, OOD speakers…)
4. The metric on a toy example (worked by hand, recomputed)
5. Scorecard table: rank, team, private score, public→private move, family, key idea, Source / "no writeup"
6. The winning solution, explained: intuition → mechanism → toy code, then **its decision log**
7. 2nd and 3rd place, each with a shorter decision log, and where they disagreed with the winner
8. Ranks 4 to 10 grouped by approach family; the best contrasting idea
9. What did not work (aggregated, with who reported it)
10. Lessons + "If you enter a competition like this" checklist
11. Sources (every writeup and repo URL used)

---

## Track A: Orientation (1 post)

| # | Slug | Post |
|---|---|---|
| A1 | `kaggle-audio-competitions-how-they-work` | How Kaggle audio competitions work: sound → waveform → spectrogram explained for a beginner; clip vs frame labels; why focal recordings and soundscapes differ; code competitions and CPU budgets; the metric zoo (padded cmAP, LWLRAP, ROC-AUC, WER, accuracy). Full inventory table, the four recurring visuals, the series' central question. Notes there has never been a Kaggle TTS contest. |

## Track B: Speech (4 posts)

| # | Slug | Competition | Hook |
|---|---|---|---|
| B1 | `kaggle-tensorflow-speech-commands-solutions` | TensorFlow Speech Recognition Challenge (2018) | 12 classes incl. "unknown" and "silence": why the hard part was the words *not* in the list, and how test-set distribution leaked through |
| B2 | `kaggle-text-normalization-challenge-solutions` | Text Normalization EN + RU (2017) | The TTS front end: "$3.5" → "three point five dollars"; rules vs seq2seq, and why most tokens are trivially copied |
| B3 | `kaggle-bengali-speech-recognition-solutions` | Bengali.AI Speech Recognition (2023) | Out-of-distribution speakers and domains; fine-tuning pretrained ASR, n-gram LM decoding, punctuation, data cleaning as the real lever |
| B4 | `kaggle-brain-to-text-25-solutions` | Brain-to-text '25 (2025) | Decoding attempted speech from neural signals: phoneme models, ensembles, LLM rescoring; ASR ideas transplanted into BCI |

## Track C: General audio tagging + off-domain (3 posts)

| # | Slug | Competition | Hook |
|---|---|---|---|
| C1 | `kaggle-freesound-audio-tagging-2018-solutions` | Freesound General-Purpose Audio Tagging (2018) | 41 everyday sounds; the moment log-mel CNNs plus mixup became the default |
| C2 | `kaggle-freesound-audio-tagging-2019-solutions` | Freesound Audio Tagging 2019 | Curated vs noisy labels: how the winners decided which noisy labels to trust |
| C3 | `kaggle-g2net-gravitational-wave-solutions` | G2Net (2021, + 2023 footnote) | Not audio, solved like audio: CQT spectrograms vs 1D CNNs on raw signal; what transfers back to sound |

## Track D: Bioacoustics (10 posts)

| # | Slug | Competition | Hook |
|---|---|---|---|
| D1 | `kaggle-2013-whale-and-bird-challenges-solutions` | Whale Detection + ICML Redux + MLSP 2013 + NIPS 2013 | The pre-deep-learning baseline: template matching, hand features, GBDT. The yardstick for everything after |
| D2 | `kaggle-cornell-birdcall-identification-solutions` | Cornell Birdcall (2020) | First big focal→soundscape gap; SED models with attention pooling; the shake-up |
| D3 | `kaggle-rainforest-connection-species-detection-solutions` | RFCx (2021) | Partial labels (true positives and false positives only): turning missing negatives into a training trick |
| D4 | `kaggle-birdclef-2021-solutions` | BirdCLEF 2021 | "nocall" detection and site/time metadata as features |
| D5 | `kaggle-birdclef-2022-solutions` | BirdCLEF 2022 | Hawaiʻi, rare species and a scored subset of 21 classes: what to do with species that have five recordings |
| D6 | `kaggle-birdclef-2023-solutions` | BirdCLEF 2023 | Kenya, CPU inference arrives: pretraining on previous years, knowledge distillation |
| D7 | `kaggle-birdclef-2024-solutions` | BirdCLEF 2024 | Western Ghats, unlabeled soundscapes become the main asset: pseudo-labelling at scale |
| D8 | `kaggle-birdclef-2025-solutions` | BirdCLEF+ 2025 | Birds + amphibians + insects + mammals, 206 species, 90-minute CPU budget; iterative self-training |
| D9 | `kaggle-birdclef-2026-solutions` | BirdCLEF+ 2026 | Pantanal, 4,094 teams: what the newest winners kept and dropped from five years of recipes |
| D10 | `birdclef-five-years-of-winning-recipes` | BirdCLEF 2021 to 2026 synthesis | The recipe strip for all six years side by side: what changed, what stayed, and why |

## Track E: Cross-cutting techniques (5 posts, 4–5k words)

Each technique post synthesises across competitions, drawing only on the banks.

| # | Slug | Post |
|---|---|---|
| E1 | `kaggle-audio-front-ends-mel-pcen-cqt` | From waveform to picture: mel, PCEN, CQT, raw 1D, pretrained embeddings (PANNs, BirdNET, Perch, wav2vec2); which won where |
| E2 | `kaggle-audio-weak-labels-and-sed-heads` | Clip labels, frame predictions: attention pooling, max vs mean, secondary labels, label smoothing for noisy tags |
| E3 | `kaggle-audio-pseudo-labeling-and-distillation` | Teacher → pseudo-label unlabeled soundscapes → student, round after round; how winners avoided confirming their own mistakes |
| E4 | `kaggle-audio-augmentation-playbook` | Mixup, background noise from soundscapes, time/frequency masking, pitch/time shift: which helped, which hurt, with the evidence |
| E5 | `kaggle-audio-validation-and-cpu-inference` | Building a CV that predicts the private LB under domain shift, and fitting an ensemble into a CPU-only time limit (ONNX/OpenVINO, model count vs size) |

## Capstone (1 post)

| # | Slug | Post |
|---|---|---|
| F1 | `kaggle-audio-speech-competitions-playbook` | The 13-year era timeline, the recurring people and codebases, and a decision playbook: given a new audio task (label type, train/test gap, data size, time budget), which recipe to start from, what to validate first, and when pseudo-labelling pays |

---

## Wave 0: build the writeup banks (before any drafting)

Same method as `kaggle-rl-writeup-bank-part1.md` (read its §"How this bank was verified" for the API recipe). One research subagent per part, each told to **summarise its findings into the bank file and return one line**, never raw API output upward.

| Bank file | Competitions |
|---|---|
| `kaggle-audio-writeup-bank-part1.md` | 2013 ×4, Text Normalization ×2, TF Speech, Freesound 2018/2019 |
| `kaggle-audio-writeup-bank-part2.md` | Cornell Birdcall, RFCx, BirdCLEF 2021, G2Net 2021 (+2023 top-3 only), BirdCLEF 2022 |
| `kaggle-audio-writeup-bank-part3.md` | BirdCLEF 2023, 2024, 2025, 2026, Bengali.AI Speech, Brain-to-text '25 |

Per competition H2: facts (dates, teams, prize, metric, data, compute/time limits from the Rules page), final private LB top 10 (rank, team, score, public rank), every top-10 writeup URL, and for ranks 1 to 3 a **decision-log extraction**: each Observation/Hypothesis/Experiment/Evidence/Decision step the writeup states, with the quoted sentence it came from and the CV/LB numbers given. Ranks 4 to 10: family, distinguishing idea, what did not work. Mark anything unconfirmed UNVERIFIED. Also check the CLEF working-notes overview papers for BirdCLEF 2021 to 2025 (they summarise top teams) and the official Brain-to-text '25 results.

## Waves (fresh session per wave; dispatch through `figure-author` / `post-verifier`)

| Wave | Posts | Bank sections |
|---|---|---|
| W0 | Build banks part1 to part3 | (API + writeups) |
| W1 | A1, D1, B2, B1, C1, C2 | part1 |
| W2 | D2, D3, D4, C3, D5, B3 | part2 + part3 Bengali |
| W3 | D6, D7, D8, D9, B4, D10 | part3 |
| W4 | E1, E2, E3, E4, E5, F1 | all synthesis sections + published posts' scorecards (Grep only) |

Drafting-agent brief: copy `.claude/plans/kaggle-llm-agent-brief.md` to `kaggle-audio-agent-brief.md` at W1 and swap in: this plan, these banks, top-10 (not top-20) scorecards, the word limits above, figure inventory built around the four recurring visuals, and the **decision-log requirement** (≥ 4 rows for 1st place, ≥ 3 for 2nd and 3rd, "not stated" allowed, never invented). Final reply line: `<slug> | words=N | figs=S static + A anim | top10 writeups covered=X/10 | decision-log rows=1st:a 2nd:b 3rd:c | gates: PASS | notes`.

**Open questions to settle at W0:** whether Bengali.AI and Brain-to-text '25 top writeups are public on Kaggle (Brain-to-text is a community-segment competition); TF Speech's leak story (confirm from writeups before writing it); the BirdCLEF 2022 scored-species count and each year's exact inference time limit (from the Rules page, not memory).

**One figure per technique and per top-10 writeup (user, 2026-12-05):** every top-10 solution subsection carries at least one figure that pictures THAT solution's key mechanism (its board/state, its pipeline as what happens to one example, its numbers), and every distinct technique explained gets its own illustration (may be shared with the solution figure when it is the same idea). Long-tail writeups need no figure. Expect 10 to 15 figures per competition post; all through ONE figure-author dispatch (it may batch), all intuitive (10-second test), box-flows still max 2.
