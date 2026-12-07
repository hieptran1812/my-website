# Kaggle Audio & Speech: Writeup Bank, Part 3b (Bengali.AI Speech, Brain-to-text '25)

Built 2026-12-08 for `.claude/plans/kaggle-audio-speech-series.md` (Wave 0).

Files: `kaggle-audio-writeup-bank-part3.md` (BirdCLEF 2023, 2024 + method), `kaggle-audio-writeup-bank-part3c.md` (BirdCLEF+ 2025), `kaggle-audio-writeup-bank-part3d.md` (BirdCLEF+ 2026), `kaggle-audio-writeup-bank-part3b.md` (Bengali.AI Speech, Brain-to-text '25). Every writeup found has a "Per-writeup technique blocks" entry (front end, backbone, head, labels/loss, augmentation, training, pseudo-labels/distillation, inference vs CPU limit, CV/LB effect, what did not work).

## How this bank was verified (read first)

- **Primary source = Kaggle's own JSON endpoints** via `.claude/scripts/kaggle-api.sh` (anonymous session + XSRF cookie), fetched 2026-12-08:
  - `competitions.CompetitionService/GetCompetition` (dates, team/competitor/submission counts, reward, `leaderboardPercentage`, `maxCpuRuntimeMinutes` / `maxGpuRuntimeMinutes`)
  - `competitions.PageService/ListPages` (Evaluation, Code Requirements, Prizes, Timeline, Data pages; the per-year inference time limit is quoted from the Code Requirements page, not memory)
  - `competitions.LeaderboardService/GetLeaderboard` (final private and public LB: rank, score, team, members, attached writeup URL)
  - `discussions.DiscussionsService/GetTopicListByForumId` (`sortBy:"TOP"`, every page of each forum) filtered on place/solution/rank titles, then `GetForumTopicById` (`includeComments:true` for non-writeup topics, whose body is `firstMessage`) and `discussions.WriteUpsService/GetWriteUpBySlug` for attached writeups not in the forum list.
- **Writeup discovery = union** of (a) every team on the final LB with a `solutionWriteUpUrl`, (b) every forum topic whose title names a place or solution, (c) external working notes / papers found on CEUR-WS, arXiv and the web. "N writeups found" counts all three.
- Every rank, team and score comes from the final LB API. Every technical claim and every decision-log row comes from the team's own writeup (quoted) or from a URL that was fetched. Decision-log cells a writeup does not support say "not stated".
- CLEF overview papers were fetched from CEUR-WS (2023 Vol-3497, 2024 Vol-3740, 2025 Vol-4038, 2026 Vol-4283). Where the overview paper and the API disagree, the API is used and the disagreement is noted.
- **UNVERIFIED** marks anything that could not be confirmed from a primary source. Each section ends with its own UNVERIFIED list.
- HTTP 429s from Kaggle (shared rate limit with other agents) were retried sequentially; no writeup in scope was dropped for rate limiting.

### Inference limits by year (Code Requirements pages)

| Year | CPU notebook limit | GPU | Classes | Test soundscapes |
| --- | --- | --- | --- | --- |
| 2023 | 120 min | disabled | 264 | ~200 x 10 min |
| 2024 | 120 min | disabled (1 min runtime if submitted) | 182 | ~1,100 x 4 min |
| 2025 | 90 min | disabled (1 min runtime if submitted) | 206 | ~700 x 1 min |
| 2026 | 90 min | disabled (1 min runtime if submitted) | 234 | ~600 x 1 min |

## Bengali.AI Speech Recognition (`bengaliai-speech`)

### Facts

| Field | Value |
| --- | --- |
| Start | 2023-07-17 (API dateEnabled; Timeline page "July 17, 2023") |
| Entry / team-merger deadline | Not recoverable: the Timeline page still shows unfilled template placeholders (`${competition.ProhibitNewEntrantsExplicitDeadline}`, `${competition.TeamMergerExplicitDeadline}`) |
| Final submission deadline | 2023-10-17 23:59 UTC (API deadline; the Timeline page placeholder `${competition.Deadline}` is also unfilled) |
| Teams / competitors / submissions | 744 teams, 866 competitors, 12,363 submissions (API). Host recap adds 5,623 registrations, 68 countries, 105 first-time competitors (8 in the top 100) (topic 448502). The private LB file has 745 rows vs 744 API teams (one row is a "[Deleted]" team) |
| Host | Bengali.AI (non-profit), with a2i (Govt. of Bangladesh), BUET and SUST acknowledged (Description) |
| Prizes | $53,000 total (API): 1st $12,000, 2nd $10,000, 3rd $10,000, 4th $10,000, 5th $8,000, plus $3,000 for the best Bangladeshi student team (Prizes page) |
| Metric | Mean Word Error Rate (Evaluation page): (1) WER per instance; (2) averaged within each domain, weighted by number of words in the sentence; (3) unweighted mean of the domain averages. Reference code: `jiwer.wer` per `domain` group, then `.mean()`. No padding/skip rules; the test annotations were normalized with bnUnicodeNormalizer (data page). Punctuation is not stripped by the metric (it is not mentioned on the Evaluation page), which is why almost every top team added a punctuation model |
| Train data | MaCro (Massively Crowdsourced) Bengali speech: about 1,200 hours from about 24,000 people in India and Bangladesh (Description); `train.csv` with `split` = `train` (algorithmically cleaned labels) or `valid` (manually reviewed labels) (data page) |
| Test data | About 20 hours, almost 8,000 MP3 files, 32 kHz, 48 kbps, mono; 18 domains, 17 of them out-of-distribution w.r.t. train; private test may contain domains absent from public; `examples/` gives one representative clip per domain (data page) |
| Inference limit | Code competition: CPU notebook <= 9 h, GPU notebook <= 9 h, internet off, freely available external data and pretrained models allowed (Code Requirements page; API maxCpu/GpuRuntimeMinutes = 540) |
| Public / private split | Public LB = 46% of test, private = 54% (API leaderboardPercentage = 46) |
| Team size / daily subs | max 5 / 5 per day (API) |
| Dataset paper | "OOD-Speech: A Large Bengali Speech Recognition Dataset for Out-of-Distribution Benchmarking", Rakib et al., arXiv 2305.09688 (fetched): 1,177.94 h train from 22,645 speakers; 23.03 h test from 17 sources |

### Final private leaderboard, top 10

| Rank | Team | Private | Public rank (score) | Writeup |
| --- | --- | --- | --- | --- |
| 1 | chimege (lhagiimn, tugstugi) | 0.372 | 1 (0.312) | [1st place solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/chimege-1st-place-solution) |
| 2 | qdv206 | 0.412 | 2 (0.328) | [2nd place solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/qdv206-2nd-place-solution) |
| 3 | Camphora (takuji, ludditep, yamashitamotokazu) | 0.418 | 4 (0.345) | [3rd place solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/camphora-3rd-place-solution) |
| 4 | hanx (hanx2smile) | 0.422 | 6 (0.351) | [4th place solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/hanx-4th-place-solution) |
| 5 | benedikt.d (benbla) | 0.429 | 3 (0.344) | [5th place solution, ensembling works](https://www.kaggle.com/competitions/bengaliai-speech/writeups/benedikt-d-5th-place-solution-ensembling-works) |
| 6 | Jonatas Grosman | 0.432 | 7 (0.353) | no public writeup found |
| 7 | ktr (kcotton21) | 0.436 | 5 (0.351) | [titled "8th place solution"](https://www.kaggle.com/competitions/bengaliai-speech/writeups/ktr-8th-place-solution) |
| 8 | Darragh & Dieter (darraghdog, christofhenkel) | 0.439 | 8 (0.360) | no public writeup found |
| 9 | depressed engineer (hoanganhpham) | 0.440 | 9 (0.365) | no public writeup found |
| 10 | DarioAr (themadrambito) | 0.449 | 14 (0.380) | [titled "11th place solution"](https://www.kaggle.com/competitions/bengaliai-speech/writeups/darioar-11th-place-solution) |

- Low shake-up. Only one team entered the top 10 from outside: DarioAr (public 14, private 10, up 4). Only one left it: DT_shakeup (public 10, private 11). Largest moves inside: hanx 6 to 4 (up 2), Camphora 4 to 3 (up 1), benedikt.d 3 to 5 (down 2), ktr 5 to 7 (down 2). DT_shakeup's writeup gives a reason: local CV "grounded in annotated OOD examples, aligns well with the public LB. This might explain the negligible shake-up in the end."
- Public to private, every top-10 score worsened by 0.05 to 0.07 WER (e.g. 1st: 0.312 to 0.372, +0.060; 10th: 0.380 to 0.449, +0.069), consistent with the private test holding domains not seen on public (data page says this may happen).
- Rank/title mismatches: ktr's writeup is titled "8th place" but the team is private rank 7; DarioAr's is titled "11th place" but is private rank 10 (DT_shakeup, also titled "11th", is rank 11). Neither writeup nor its comment thread (fetched via API for 448074 and 448126) says why. The host recap (448502, posted 2023-10-19, one day after both writeups) says "We've cleaned the leaderboard and disqualified some teams that have violated the rules", which would shift ranks up by one, but no source ties the two mismatches to that cleanup. **UNVERIFIED**.

### All published writeups (30 writeups found)

All on Kaggle; no external blog/arXiv writeup by a top-10 team found (web searches for Darragh & Dieter, Jonatas Grosman, depressed engineer, and for any winners' paper returned nothing). Rank = private rank from the LB file; "(unattached)" = forum topic not linked as an official writeup, rank as claimed in title.

| Private rank | Team | Title / URL | One-line key idea |
| --- | --- | --- | --- |
| 1 | chimege | [1st place solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/chimege-1st-place-solution) | Whisper-medium + 12k Bengali tokenizer, iterative WER<15% pseudo-label cleaning of external corpora + YouTube pseudo-labels + 4-model MuRIL punctuation ensemble |
| 2 | qdv206 | [2nd place solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/qdv206-2nd-place-solution) | IndicWav2Vec CTC with heavy/light audiomentations by speech type, concat augment, drop top-10% WER samples, 6-gram KenLM, IndicBERTv2+LSTM punctuation |
| 3 | Camphora | [3rd place solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/camphora-3rd-place-solution) | IndicWav2Vec trained on valid split then WER<0.75 train samples (~70% of data), 5-gram LM, Demucs denoise with token-count switch, XLM-R punctuation |
| 4 | hanx | [4th place solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/hanx-4th-place-solution) | wav2vec2-xls-r-1b CTC, 3 stages, composite segment/concat augmentation, keep best 70% of comp data, 6/7-gram KenLM on IndicCorp |
| 5 | benedikt.d | [5th place solution, ensembling works](https://www.kaggle.com/competitions/bengaliai-speech/writeups/benedikt-d-5th-place-solution-ensembling-works) | Quality filtering fixed CV/LB mismatch; ensemble by concatenating frozen ASR hidden states into a new Transformer encoder + CTC |
| 7 | ktr | [8th place solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/ktr-8th-place-solution) | IndicWav2Vec with punctuation in CTC vocab and 45 GB-corpus 5-gram LM; 3-model ensemble by picking the sentence with best KenLM score |
| 10 | DarioAr | [11th place solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/darioar-11th-place-solution) | Single Whisper-medium, metadata-rule cleaning, paired-audio training, correct >30 s / >448-token long-form decoding (LB 0.43 to 0.38) |
| 11 | DT_shakeup | [11th place solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/dt-shakeup-11th-place-solution) | wav2vec2 CTC on filtered Common Voice + OpenSLR37, Oscar in n-gram, XLM-R-large punctuation, ARPA over BIN (+0.007) |
| 14 | neilus | [14th Place Solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/neilus-14th-place-solution-for-the-bengali-ai-spee) | Fine-tuned indicwav2vec_v1_bengali + xashru punctuation-restoration tool (public 0.38) |
| 17 (unattached) | nyleve | [17th place: Curriculum learning ??](https://www.kaggle.com/competitions/bengaliai-speech/discussion/448579) | IndicWav2Vec trained in 6 stages ordered by WER and MOS, half of comp data + CV13 |
| 20 | Bengal Tigers | [20th Rank Solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/bengal-tigers-20th-rank-solution) | Wav2Vec on external sets, drop comp samples WER>0.5, retrain, n-gram (0.407 to 0.396 public) |
| 22 | This team started loafing | [22nd Place Solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/this-team-started-loafing-22nd-place-solution) | Further fine-tune of a public Wav2Vec2ForCTC checkpoint on Common Voice 13 |
| 23 | HuBERT | [23nd Solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/hubert-23nd-solution-my-first-competition-medal) | Screened ~10 HF Bengali wav2vec2 checkpoints, then ASR + KenLM |
| 24 | Bayartsogt Yadamsuren | [24th in two weeks](https://www.kaggle.com/competitions/bengaliai-speech/writeups/bayartsogt-yadamsuren-24th-in-two-weeks-and-no-spa) | xls-r-300m + 16 GB 5-gram KenLM, AudioSet background-noise augmentation; [code](https://github.com/bayartsogt-ya/bengali-speech-2023) |
| 31 | AudioAlchemists | [31st place silver medal solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/audioalchemists-31st-place-silver-medal-solution-m) | IndicWav2Vec; whole comp data hurt, filtered + OpenSLR + TTS data |
| 40 | BengalX | [40th Place Solution without External Dataset](https://www.kaggle.com/competitions/bengaliai-speech/writeups/bengalx-40th-place-solution-without-external-datas) | Host-metadata filter (YellowKing vs Google preds, mos_pred > 2), ~100k samples |
| 41 (unattached) | arunodhayan | [41st place solution](https://www.kaggle.com/competitions/bengaliai-speech/discussion/448020) | wav2vec2-large-960h-lv60-self + speed/volume/reverb/noise aug + LM |
| 44 | yulik-norman-owen | [44th Place Solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/yulik-norman-owen-44th-place-solution) | Public training notebook + Common Voice audio |
| 57 | Overfitting Butter Chicken | [57th Place Solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/overfitting-butter-chicken-57th-place-solution-for) | IndicWav2Vec 2 epochs on sampled train+valid, bnUnicodeNormalizer preprocessing |
| 66 | (no team name) | [66th Place Solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/66th-place-solution-for-the-bengali-ai-speech-reco) | IndicWav2Vec 3 epochs on SLR53/37 + CV13 + subsampled comp data |
| 67 | Shobdo | [67th Place Solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/shobdo-67th-place-solution-bronze-lb-0-515) | Own KenLM on public notebook: public 0.445 to 0.436, private 0.534 to 0.515 |
| 75 (unattached) | vaishsnavii | [75th Place Solution](https://www.kaggle.com/competitions/bengaliai-speech/discussion/451204) | Wav2Vec2 CTC + LM decoding pipeline walkthrough |
| 78 (unattached) | pritamsinha23 | [My 78th Position Solution](https://www.kaggle.com/competitions/bengaliai-speech/discussion/450682) | Fine-tuned a shared checkpoint on a small subset + 5-gram |
| 81 | Yash Goel | [81st Place Solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/yash-goel-81st-place-solution-for-bengali-ai-speec) | Public notebook on CV13 + Optuna decoding params (beam 1024) |
| 90 | samson | [90th Place Solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/samson-90th-place-solution-for-the-bengali-ai-spee) | 3-day entry, frozen feature encoder fine-tune |
| 92 | KhanhVD | [92th Place Solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/khanhvd-92th-place-solution) | xls-r-300m-bengali 1 epoch on a subset + public 5-gram |
| 119 | Abheeshth Mishra | [119 rank solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/abheeshth-mishra-119-rank-solution) | Public notebook + tuned decoding params |
| 250 | Tushar Talukder | [A low ranked solution](https://www.kaggle.com/competitions/bengaliai-speech/writeups/tushar-talukder-a-low-ranked-solution) | IndicWav2Vec on 30k subset with Kaggle free GPU, checkpoint chaining |
| 273 | Jainam213 | [My Fails (Solution)](https://www.kaggle.com/competitions/bengaliai-speech/writeups/jainam213-my-fails-solution) | Negative results: spectrogram-as-image, inference denoising, linear probe |
| 699 | Saeideh Mousavi | [699th Rank](https://www.kaggle.com/competitions/bengaliai-speech/writeups/saeideh-mousavi-699th-rank-for-bengali-ai-speech-r) | Whisper-small 200k steps with MUSAN + pitch augmentation |

Companion topics by the 1st-place author (not writeups): [1st place model and inference notebook](https://www.kaggle.com/competitions/bengaliai-speech/discussion/447970) (states "public LB0.313 / private LB0.373"; notebook https://www.kaggle.com/tugstugi/bengali-ai-asr-competition; weights https://www.kaggle.com/datasets/tugstugi/bengali-ai-asr-submission) and [1st place cleaned/pseudo data](https://www.kaggle.com/competitions/bengaliai-speech/discussion/448110) (pseudo-labelled YouTube + cleaned OpenSLR 37/53, MadASR, Shrutilipi, MaCro, Kathbath transcripts: https://www.kaggle.com/datasets/tugstugi/bengali-asr-data; long audios mixed with background noise: https://www.kaggle.com/datasets/tugstugi/bengali-asr-long-data). Note the notebook topic quotes 0.313/0.373 while the LB and writeup give 0.312/0.372.

Are the top writeups public? Yes for ranks 1 to 5, 7 and 10 (7 of top 10). Ranks 6 (Jonatas Grosman), 8 (Darragh & Dieter) and 9 (depressed engineer) have no attached writeup, no topic authored by them among the 182 forum topics in `topics-bengaliai-speech.jsonl` (searched by title and author), and no external writeup in web search. A community index topic ([Winners Solutions, 450884](https://www.kaggle.com/competitions/bengaliai-speech/discussion/450884)) lists only the writeups above.

### Decision logs, ranks 1 to 3

#### 1st: chimege (tugstugi, lhagiimn)
URL: https://www.kaggle.com/competitions/bengaliai-speech/discussion/447961

Summary: a single OpenAI whisper-medium seq2seq model (no CTC, no n-gram LM) trained with the HF trainer on 8x 48 GB RTX A6000 (bs 8, lr 1e-5, 50k steps), with spectrogram dithering, time/frequency masking, 16k to 8k to 16k resampling and libsonic speed/pitch augmentation. Data: OpenSLR 37, OpenSLR 53, MadASR, Shrutilipi, MaCro, Kathbath, GoogleTTS audio and pseudo-labelled YouTube. Inference max_length 260, num_beams 4, chunk_length_s 20.1. Punctuation is a separate ensemble of 4 token classifiers on google/muril-base-cased (6, 8, 11, 12 layers; labels period, comma, question mark; bs 64, lr 2e-4, max_seq_length 512) trained on normalized IndicCorp v2 Bangla. The author's thesis: "OpenAI Whisper works really well for OOD audios [...] The downside is it is very sensitive to the annotation noise. So fixing the annotation noise, is the most crucial part of this competition."

| # | Observation | Hypothesis | Experiment | Evidence | Decision | Quote |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Competition labels not validated; Whisper sensitive to label noise | Start from cleaner corpora | Initial model on OpenSLR, texts normalized, Bengali-digit texts filtered, punctuation removed; plus 420k IndicCorp texts synthesized with GoogleTTS | not stated | Bootstrap on OpenSLR + TTS | "Because the competition dataset was not validated, the initial model was trained on OpenSLR datasets." |
| 2 | External/comp corpora have noisy transcripts | Model-based filtering cleans them | Infer on MadASR, Shrutilipi, MaCro, Kathbath; keep audios with WER < 15%; retrain; 3 rounds | 8% WER on MaCro valid; public ~0.380 | Keep iterative filter | "We included audios with a WER of less than 15% in the next training phase." |
| 3 | Most training audios are short | Longer training clips match long test audio | Merged short audios into ~70k longer audios | public ~0.380 to ~0.370 | Keep | "we merged some short audios to create around 70k longer audios" |
| 4 | Original tokenizer slow on Bengali | Bengali tokenizer shortens sequences, frees time budget | Trained a 12k-vocab Whisper tokenizer | beams up to 8 at chunk 20.1 s in < 7 h (9 h limit) | Keep (final config beam 4) | "we were able to perform inference with a num_beam value of up to 8 and a chunk_length_s of 20.1 seconds in less than 7 hours" |
| 5 | Need more OOD-like audio | YouTube pseudo-labels add domain diversity | Pseudo-labelled some YouTube videos | public ~0.360 | Keep, then scale | "we applied pseudo labeling to some YouTube videos" |
| 6 | Metric scores punctuated text | Punctuation restoration reduces WER | 4 MuRIL punctuation models combined | public ~0.360 to ~0.325 | Keep | "When we combined the predictions of four punctuation models, our public leaderboard score improved to around 0.325." |
| 7 | More pseudo-data helped | Scale YouTube pseudo-labels | Added more pseudo-labelled YouTube | public 0.312, private 0.372 | Final | "our public leaderboard score further improved to 0.312 (private LB 0.372)" |

Links: notebook https://www.kaggle.com/tugstugi/bengali-ai-asr-competition; model https://www.kaggle.com/datasets/tugstugi/bengali-ai-asr-submission; data https://www.kaggle.com/datasets/tugstugi/bengali-asr-data and https://www.kaggle.com/datasets/tugstugi/bengali-asr-long-data. No paper found.

#### 2nd: qdv206 (solo)
URL: https://www.kaggle.com/competitions/bengaliai-speech/discussion/447976

Summary: three components. ASR: `ai4bharat/indicwav2vec_v1_bengali` CTC fine-tuned on comp data + Shrutilipi + MADASR + ULCA (few thousand still-downloadable samples), with MUSAN music and DNS Challenge 2020 noise; text normalized, punctuation removed except `.` and `-`. LM: 6-gram KenLM on IndicCorp V1+V2, Bharat Parallel Corpus, Samanantar, a Bengali poetry dataset, WMT News Crawl, a hate-speech corpus. Punctuation: `ai4bharat/IndicBERTv2-MLM-Sam-TLM` + LSTM head, punctuation set `।,?!`, 6 epochs, cosine, lr 3e-5, 15% token masking, 3-fold ensemble on 3 IndicCorp subsets, beam-search decoding. Inference: HF `AutomaticSpeechRecognitionPipeline` with `chunk_length_s=14, stride_length_s=(6, 3)`. No CV or LB numbers given per step.

| # | Observation | Hypothesis | Experiment | Evidence | Decision | Quote |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Read speech (comp, MADASR) vs spontaneous (Shrutilipi, ULCA) | Read speech needs heavier augmentation to look OOD | audiomentations: TimeStretch 0.8 to 2.0, RoomSimulator, DNS/MUSAN noise at 5 to 30 dB SNR, Gaussian noise, Gain; lighter for spontaneous | not stated | Kept | "apply heavy augmentation for read speech (comp data, MADASR) and lighter augmentation for spontaneous speech" |
| 2 | Training clips shorter than OOD test | Concatenation matches length distribution | Random concatenation of short samples | not stated | Kept | "randomly concatenate short samples together to make length distribution of training set closer to OOD test set" |
| 3 | Noisy labels | Self-filtering after a first fit | Fit on all data, then remove ~10% highest-WER samples | not stated | Kept | "First fit on all training data, then remove about 10% with highest WER after fitted from train set." |
| 4 | not stated | not stated | Unfrozen feature encoder; cosine with restarts: 5 epochs at 4e-5, 3 at 3e-5, 3 at 2e-5; SpecAugment mask_time_prob 0.1, mask_feature_prob 0.05 | not stated | Kept | "Don't freeze feature encoder." |
| 5 | Metric counts punctuation | Separate punctuation model | IndicBERTv2 + LSTM, 3 folds, beam search | not stated | Kept | "Train token classification model to add the following punctuation set: `।,?!`" |

Links: training code https://github.com/quangdao206/Kaggle_Bengali_Speech_Recognition_2nd_Place_Solution; inference https://www.kaggle.com/code/qdv206/2nd-place-bengali-speech-infer/. No paper found.

#### 3rd: Camphora (takuji, ludditep, yamashitamotokazu)
URL: https://www.kaggle.com/competitions/bengaliai-speech/discussion/447957

Summary: `ai4bharat/indicwav2vec_v1_bengali` CTC trained only on competition data, cleaned by a valid-split model ("something like an adversarial validation"), about 70% of comp data kept; 5-gram KenLM on comp text, IndicCorp v2, Common Voice, FLEURS, OpenSLR, OpenSLR37 and OSCAR (bnUnicodeNormalizer, punctuation stripped); length-sorted dynamic batching; Demucs denoising gated per clip; punctuation token classifiers on xlm-roberta-large and xlm-roberta-base (punctuation `[ ,।?-]`, train.csv + IndicCorp v2).

| # | Observation | Hypothesis | Experiment | Evidence | Decision | Quote |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Low-quality samples; fine-tuning on all comp data hurt | Train on clean subset first, then let it pick clean train samples | Fine-tune on split=valid, predict split=train, add samples with WER < 0.75, retrain from scratch | public baseline LB 0.405 | Kept (~70% of data) | "mindlessly fine-tuning a model with all the CD deteriorated its performance" |
| 2 | Many OOV words in OOD data | Large-text LM fixes OOV | 5-gram on large external text | ~0.01 better than the "arijitx/wav2vec2-xls-r-300m-bengali" LM | Kept | "we thought training strong LM with large external text data is important" |
| 3 | End padding hurt CTC | Sort by length, dynamic padding | Sorted inference batches | faster and better (no number) | Kept | "Padding at the end of audios negatively affected CTC" |
| 4 | Noisy OOD audio | Music source separation denoises | Demucs on test audio | +0.003 LB | Kept | "We utilized Demucs to denoise audios." |
| 5 | Demucs sometimes made audio worse | Shorter output with Demucs signals damage | Decode both (beam_width 10); if Demucs version has fewer tokens, use the raw one | +0.001 LB | Kept | "Demucs sometimes make the audio worse" |
| 6 | Metric counts punctuation | Punctuation model between words | XLM-R token classifiers; PAD loss weight 0.0 | > 0.030 LB; PAD weight 0 improved CV | Kept | "These improved LB by more than 0.030." |

Links: CTC + LM code https://github.com/sagawatatsuya/BengaliAI_Speech_Recognition_3rd_solution/tree/main; punctuation code https://github.com/espritmirai/bengali-punctuation-model; inference https://www.kaggle.com/code/takuji/3rd-place-solution?scriptVersionId=147177786. No paper found.

### Ranks 4 to 10 scorecards

ASR-adapted fields (the brief's bird-audio fields mapped: front end = input handling; distillation/export = runtime tricks).

| Rank | Team | Backbone | Input / inference handling | Decoder / LM | Augmentation | Data cleaning / pseudo-labels | Punctuation | Ensemble | Runtime tricks | Did not work |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | hanx | facebook/wav2vec2-xls-r-1b, Wav2Vec2ForCTC, 3 stages with different seeds; AdamW wd 0.05; custom warmup + cosine, init lr 1e-5, min 5e-6, 1000 warmup steps, 120 "epochs" of 1000 iters | not stated | KenLM 6-gram on IndicCorp v1+v2 (an update says the 7-gram, same score, was the final submission); output normalization + "dari" post-processing | TimeStretch 0.9 to 1.1, Gain, PitchShift +/-4, MUSAN noise 3 to 30 dB or Gaussian; composite: per-third-segment aug, concat of two augmented clips, both | arijitx xls-r-300m model scores all comp data, keep best 70%; no external audio | not stated | not stated (seed stages, not an ensemble) | not stated | external audio (OpenSLR, Shrutilipi), DeepFilterNet denoise, xls-r-2b, whisper-small, BanglaLM corpus, spelling-correction model, 4th stage. Code: https://github.com/HanxSmile/lavis-kaggle, https://www.kaggle.com/code/hanx2smile/4th-place-solution-inference-code |
| 5 | benedikt.d | IndicWav2Vec with reinitialized CTC (from YellowKing pipeline), 210k steps bs 16 lr 8e-5 (0.452 without LM); xls-r-1b 135k steps lr 1e-5 (0.454) | logits computed and stored first, then decoded | 5-gram KenLM pruned "0 0 0 2 2", charset limited to train set, numbers/foreign text replaced by special tokens | not stated | Removed samples by MOS score, then relabel and drop WER > 0.5 (own model and YellowKing); "This resolved the local overfitting issue" | XLM-RoBERTa-large (xashru repo), ~0.02; forcing `।` or `?` after last word +0.002 | Concatenate last hidden states of frozen fine-tuned models, new Transformer encoder + CTC, 7k steps bs 8: full pipeline 0.355 to 0.344 | `decoder.cleanup()` because pyctcdecode does not release RAM | logit averaging (misaligned CTC outputs). Code: https://github.com/bd317/BengaliAI_Speech_Recognition_5th_solution, https://www.kaggle.com/code/benbla/5th-place-solution/notebook |
| 6 | Jonatas Grosman | no public writeup found | | | | | | | | |
| 7 | ktr | IndicWav2Vec from pretrained (not Bengali fine-tuned) checkpoint, converted from fairseq, custom vocab | not stated | 5-gram on IndicCorp v1+v2, BanglaLM, mC4 (45 GB text, ~22 GB .bin); alpha/beta/beam tuned on example audio: +0.01 early, ~0.003 late | not stated | Filter > 20 chars per audio second and yellow_king CER > 0.6; train on subsets, add samples back by WER over several rounds; external Kathbath, OpenSLR 37/53, ULCA also filtered | Punctuation in CTC vocab and LM corpus: 0.44 to 0.428 | 3 models (data and decoding variants), pick sentence with highest KenLM score: +0.006 to 0.008 public and private | not stated | xls-r-300m, DeepFilterNet, adding Assamese |
| 8 | Darragh & Dieter | no public writeup found | | | | | | | | |
| 9 | depressed engineer | no public writeup found | | | | | | | | |
| 10 | DarioAr | single Whisper-medium, beam 4 | handles audio > 30 s and > 448 tokens: LB 0.43 to 0.38 (method in a comment reply) | none | SpecAugment, SpecAugment++, CutOut | Host-metadata rule: (ykg_wer < 0.6 or ggl_wer < 0.6) and per-client WER < 0.7 and mos_pred > 1.5; ~80% of samples shown as pairs of two audios | not stated | single model | not stated | not stated. Inference: https://www.kaggle.com/code/themadrambito/11th-place-whisper-inference |

### Organizer recap and papers

- **Host recap** ([448502](https://www.kaggle.com/competitions/bengaliai-speech/discussion/448502), Kaggle Team, 2023-10-19): 5,623 registrations, 866 participants, 744 teams, 12,363 submissions, 68 countries; 105 first-timers (8 in top 100); leaderboard "cleaned" with some teams disqualified; swag for the 50 most-upvoted official writeups.
- **Host data-quality release** ([433469](https://www.kaggle.com/competitions/bengaliai-speech/discussion/433469), imtiazprio, 2023-08-21, "Training Set Metadata, Model Predictions and Data Quality Scores Released"; title from topic list, body not read): the metadata (`ykg_wer`, `ggl_wer`, `mos_pred`, per-client WER, as named in the 10th and 40th writeups) became the standard cleaning signal. 5th place also cites a host reply that "there are no new characters in the test data".
- **Dataset paper**: Rakib, Dip, Alam et al., "OOD-Speech: A Large Bengali Speech Recognition Dataset for Out-of-Distribution Benchmarking", arXiv 2305.09688 (https://arxiv.org/abs/2305.09688), 15 authors: 1,177.94 h train, 22,645 speakers, 23.03 h test from 17 sources (TV drama, audiobooks, talk shows, online classes, Islamic sermons). The Kaggle data page cites it as "Proc. Interspeech 2023"; the arXiv page lists no venue (**UNVERIFIED** venue).
- **Winners' papers**: none found (web searches for a paper by chimege/tugstugi, qdv206, Camphora, or a host paper summarizing top solutions returned nothing; Bengali.AI's competitions page https://bengaliai.github.io/competitions links no paper). The 1st-place Whisper-medium weights later reappear as a baseline in 2026 Bengali long-form ASR papers (search snippets only, e.g. arXiv 2602.21741, 2603.03158; not opened).
- Brief's CLEF part does not apply (not a LifeCLEF task).

### Per-writeup technique blocks (all 30 writeups)

Fields: **Front end** (sample rate, resampling, VAD/denoise, features); **Model** (exact checkpoint); **Tokenizer**; **Decoder** (CTC/seq2seq, beam, KenLM order + corpus, alpha/beta); **Data** (sets, cleaning, WER/MOS filters, pseudo-labels); **Text + punctuation**; **Augmentation**; **Training**; **Inference** (chunking, ensemble, runtime vs 9 h); **Reported effects** (exact numbers); **Did not work**. "not stated" = absent from the writeup.

#### Rank 1, chimege (447961)
- Front end: raw audio to Whisper log-mel; resampling 16 kHz to 8 kHz to 16 kHz used as augmentation; spectrogram dithering; no denoiser stated.
- Model: OpenAI whisper-medium (HF trainer).
- Tokenizer: retrained Whisper tokenizer, 12k vocab on Bengali text (original was "slow on Bengali audios").
- Decoder: autoregressive beam search, num_beams 4 (up to 8 tested), max_length 260; no n-gram LM.
- Data: OpenSLR 37, OpenSLR 53, MadASR, Shrutilipi, MaCro, Kathbath, GoogleTTS audio of 420k IndicCorp sentences, pseudo-labelled YouTube. 3 rounds of keeping audios with WER < 15% from the current model; ~70k merged long audios.
- Text + punctuation: normalized, Bengali-digit texts filtered, punctuation removed for ASR; punctuation by 4 google/muril-base-cased token classifiers (6, 8, 11, 12 layers; period, comma, question mark; bs 64, lr 2e-4, max_seq_length 512) on normalized IndicCorp v2.
- Augmentation: spectrogram time/frequency masking, dithering, 8 kHz resample round-trip, libsonic speed/pitch.
- Training: 8x 48 GB RTX A6000, bs 8, lr 1e-5, 50k steps.
- Inference: chunk_length_s 20.1; beam 8 at 20.1 s fit "in less than 7 hours".
- Reported effects: 3 rounds of filtering gave 8% WER on MaCro valid and public ~0.380; merged long audio ~0.370; YouTube pseudo-labels ~0.360; 4 punctuation models ~0.325; more YouTube 0.312 public / 0.372 private.
- Did not work: not stated.

#### Rank 2, qdv206 (447976)
- Front end: not stated beyond HF pipeline; no denoiser.
- Model: `ai4bharat/indicwav2vec_v1_bengali` (CTC), feature encoder not frozen.
- Tokenizer: character CTC vocab; punctuation removed except `.` and `-`.
- Decoder: CTC + 6-gram KenLM on IndicCorp V1+V2, Bharat Parallel Corpus Collection, Samanantar, Bengali poetry dataset, WMT News Crawl, Bengali hate-speech corpus; alpha/beta not stated.
- Data: competition data, Shrutilipi, MADASR, ULCA (a few thousand downloadable samples); MUSAN music and DNS Challenge 2020 noise for mixing. After a first fit, removed ~10% highest-WER training samples.
- Text + punctuation: all data normalized; punctuation model `ai4bharat/IndicBERTv2-MLM-Sam-TLM` + LSTM head, labels `।,?!`, 6 epochs, cosine, lr 3e-5, 15% token masking, 3 folds on 3 IndicCorp subsets, beam-search decoding.
- Augmentation (read speech): TimeStretch 0.8 to 2.0 (p 0.5), RoomSimulator (p 0.3), OneOf (p 0.7) of DNS noise / MUSAN music at 5 to 30 dB SNR with PolarityInversion, or Gaussian noise 0.005 to 0.015; Gain +/-6 dB (p 0.2). Lighter for spontaneous speech. Concat augment. SpecAugment mask_time_prob 0.1, mask_feature_prob 0.05.
- Training: cosine with warm restarts: 5 epochs peak 4e-5, 3 epochs peak 3e-5, 3 epochs peak 2e-5.
- Inference: `pipe(w, chunk_length_s=14, stride_length_s=(6, 3))`; runtime not stated.
- Reported effects: no per-technique numbers.
- Did not work: not stated.

#### Rank 3, Camphora (447957)
- Front end: Demucs (music source separation) denoising, switched per clip (keep raw audio when the Demucs transcript has fewer tokens); length-sorted batches with dynamic padding.
- Model: `ai4bharat/indicwav2vec_v1_bengali` CTC.
- Tokenizer: character CTC; removed comma, question mark, period, exclamation, hyphen, semicolon, colon, double quote, dari and the long dash from text.
- Decoder: 5-gram KenLM on CD, IndicCorp v2, Common Voice, FLEURS, OpenSLR, OpenSLR37, OSCAR text; beam_width 10 for the Demucs check pass; alpha/beta not stated.
- Data: competition data only; first model on split=valid, then add split=train with WER < 0.75; ~70% of CD used.
- Text + punctuation: bnUnicodeNormalizer; punctuation token classifiers xlm-roberta-large and xlm-roberta-base (XLMRobertaForTokenClassification) on train.csv + IndicCorp v2, classes `[ ,।?-]`, PAD loss weight 0.0.
- Augmentation: not stated.
- Training: not stated.
- Inference: two-pass decode for the Demucs switch; runtime not stated.
- Reported effects: data cleaning gave public LB 0.405 baseline; LM ~0.01 better than the arijitx LM; Demucs +0.003; Demucs switch +0.001; punctuation "more than 0.030".
- Did not work: not stated in the body on disk.

#### Rank 4, hanx (447995)
- Front end: not stated; DeepFilterNet denoise tried and dropped.
- Model: facebook/wav2vec2-xls-r-1b, Wav2Vec2ForCTC, trained in 3 stages with different seeds.
- Tokenizer: not stated (character CTC).
- Decoder: KenLM 6-gram on IndicCorp v1 + v2 deduplicated (7-gram actually used in final, "even though their scores are the same"); then normalization and dari post-processing.
- Data: competition data only; a model from arijitx/wav2vec2-xls-r-300m-bengali scores all samples, keep best 70%.
- Text + punctuation: corpus cleaning keeps only `ঀ-৿` and whitespace, bnorm per word, drop sentences with < 2 words; no punctuation model stated.
- Augmentation: TimeStretch 0.9 to 1.1 (p 0.2), Gain +/-6 dB (p 0.1), PitchShift +/-4 semitones (p 0.2), OneOf (p 0.5) MUSAN noise 3 to 30 dB or Gaussian 0.005 to 0.015; composite: per-third segment aug, concat of two augmented utterances, or both.
- Training: AdamW (wd 0.05, betas 0.9/0.999), custom warmup + cosine: init_lr 1e-5, min_lr 5e-6, warmup_start_lr 1e-6, warmup 1000 steps, max_epoch 120, 1000 iters/epoch.
- Inference: not stated.
- Reported effects: not stated.
- Did not work: external data (OpenSLR, Shrutilipi), DeepFilterNet, wav2vec2-xls-r-2b, whisper-small, BanglaLM corpus for LM, spelling-correction model, a 4th stage.

#### Rank 5, benedikt.d (448006)
- Front end: not stated.
- Model: IndicWav2Vec with reinitialized CTC (YellowKing pipeline base); also facebook/wav2vec2-xls-r-1b.
- Tokenizer: not stated.
- Decoder: 5-gram KenLM pruned "0 0 0 2 2", charset restricted to training characters, numbers/foreign text to special tokens; corpora IndicCorp, SLR, comp data; Wav2Vec2ProcessorWithLM disassembled (logits saved, then decoded, `decoder.cleanup()`).
- Data: excluded samples by MOS ("mos-score of >2.0" as written), then relabel and drop WER > 0.5 for own model and for YellowKing.
- Text + punctuation: XLM-RoBERTa-large (xashru repo); forced `।` or `?` after the last word.
- Augmentation: not stated.
- Training: IndicWav2Vec 210k steps bs 16 lr 8e-5; xls-r-1b 135k steps lr 1e-5; overfitting at 40k steps (bs 16, lr 3e-5) before cleaning.
- Inference: ensemble by concatenating last hidden states of frozen fine-tuned models into a new Transformer encoder + CTC (trained 7k steps, bs 8; idea from arXiv 2206.05518).
- Reported effects: no-LM 0.48x early; MOS filter 0.472; after cleaning 0.452 (no LM); xls-r-1b 0.454; ensemble 0.355 to 0.344 (full pipeline); punctuation ~0.02; forced end punctuation +0.002.
- Did not work: logit averaging across models (misaligned); adding more LM data beyond a point.

#### Rank 7, ktr (448074, titled "8th")
- Front end: DeepFilterNet tried, not used.
- Model: IndicWav2Vec pretrained checkpoint (fairseq converted to HF), not a Bengali fine-tuned checkpoint.
- Tokenizer: custom character vocab including the top four punctuation symbols of the comp data (comment reply).
- Decoder: pyctcdecode + 5-gram KenLM on IndicCorp v1+v2, BanglaLM, mC4 (45 GB text, 5gram.bin ~22 GB), punctuation included in LM corpus; alpha, beta, beam_width tuned on example audio.
- Data: filter > 20 characters per audio second; filter yellow_king CER > 0.6; train on subsets and add back samples by WER over several rounds; external Kathbath, OpenSLR 37, 53, ULCA, also filtered.
- Text + punctuation: punctuation predicted by CTC + LM, no separate model.
- Augmentation: not stated.
- Training: not stated.
- Inference: 3 models varying data and decoding; pick sentence with highest `kenlm.LanguageModel.score`.
- Reported effects: LM tuning +0.01 early, ~0.003 late; punctuation in vocab 0.44 to 0.428; rescoring ensemble +0.006 to 0.008 public and private.
- Did not work: xls-r-300m (good on Common Voice CV, poor on test), DeepFilterNet (inconsistent LB), adding Assamese.

#### Rank 10, DarioAr (448126, titled "11th")
- Front end: Whisper features; not stated otherwise.
- Model: single Whisper medium.
- Tokenizer: not stated.
- Decoder: beam 4; no n-gram LM.
- Data: rule on host metadata: (ykg_wer < 0.6 or ggl_wer < 0.6) and (total_wer_by_client_ykg < 0.7 or total_wer_by_client_ggl < 0.7) and mos_pred > 1.5.
- Text + punctuation: not stated.
- Augmentation: SpecAugment, SpecAugment++, CutOut; ~80% of data shown as pairs of two audios (singles kept "to prevent hallucinations").
- Training: not stated.
- Inference: long-form handling for audio > 30 s and output > 448 tokens (comment reply describes continuing from the last timestamp).
- Reported effects: long-form handling LB 0.43 to 0.38.
- Did not work: not stated.

#### Rank 11, DT_shakeup (447986)
- Front end: FAIR Denoiser and NVIDIA CleanUNet tried, fell short.
- Model: wav2vec2 CTC (checkpoint not stated).
- Tokenizer: not stated.
- Decoder: KenLM with OSCAR corpus; ARPA preferred over BIN; trimmed 4-gram ~12 GB for the 13 GB RAM limit; Optuna-searched decoding params.
- Data: fine-tuned on filtered Common Voice (by umongsain), then OpenSLR 37; OpenSLR 53 and FLEURS judged harmful/noisy.
- Text + punctuation: xlm-roberta-large (xashru config) for `! , ? । -`.
- Augmentation: torch-audiomentations, background music (author thinks overdone).
- Training: not stated.
- Inference: not stated.
- Reported effects: Common Voice 0.439 to 0.428; OpenSLR 37 0.428 to 0.414; ARPA over BIN +0.007.
- Did not work: denoisers, heavy BGM aug; hyphen restoration hard.

#### Rank 14, neilus (447965)
- Front end: not stated; facebookresearch denoiser lowered LB and CV.
- Model: `ai4bharat/indicwav2vec_v1_bengali` Wav2vec2CTC (from ttahara's public notebook); GitHub repo and notebook are named "16th solution" (https://github.com/Neilsaw/kaggle_Bengali.AI_ASR_16th_solution).
- Tokenizer: not stated.
- Decoder: KenLM from `arijitx/wav2vec2-xls-r-300m-bengali` plus unigrams.txt, beam width 1500.
- Data: two subsets via host metadata: Easy (YKG WER < 0.1) and Hard (0.3 < WER < 1.5, CER < 0.15, MOS_PRED > 3).
- Text + punctuation: XLM-RoBERTa-large from xashru (needs transformers==2.11.0, run after LM in a fresh process).
- Augmentation: white noise only (+0.001 LB); other noises did not help.
- Training: not stated. Validation on LB only ("domain shift ... too significant" for local CV).
- Inference: not stated.
- Reported effects (public / private): baseline 0.471 / 0.564; Easy data 0.425 / 0.508; beam 1500 0.423 / 0.506; punctuation 0.400 / 0.488; unigrams 0.395 / 0.48; Hard data 0.380 / 0.458.
- Did not work: NER for "-" restoration, own LM and own punctuation model on MaCro text only, denoiser, varied noise.

#### Rank 17 (unattached), nyleve (448579)
- Front end: DeepFilterNet (16 kHz, no resampling) degraded LB by 0.002 to 0.003.
- Model: `ai4bharat/indicwav2vec_v1_bengali`.
- Tokenizer: not stated.
- Decoder: 5-gram KenLM on ai4bharat text, hate speech, Quran text, poetry, Shrutilipi, Samanantar, indicTTS, BanglaLM text.
- Data: almost half of comp data + CV13 (497,574 samples), curriculum in 6 stages ordered by WER and MOS pred.
- Text + punctuation: added neilus's (14th) punctuation model after the deadline.
- Augmentation: none except default SpecAugment.
- Training: 6 stages (final checkpoint at "111k" per notebook name); other details not stated.
- Inference: not stated.
- Reported effects: 0.405 model; with the big LM 0.385; with punctuation 0.359 (public).
- Did not work: DeepFilterNet without per-domain selection.

#### Rank 20, Bengal Tigers (448066)
- Front end: not stated.
- Model: Wav2Vec (checkpoint not stated) with "MSD as Final layer instead of Linear layer".
- Tokenizer: not stated.
- Decoder: n-gram from Common Voice text.
- Data: step 1 train 5 epochs on OpenSLR37, OpenSLR53, FLEURS, Common Voice; score comp train data, drop WER > 0.5 (kept 50 to 60%); step 3 train 20 epochs on all.
- Text + punctuation: not stated.
- Augmentation: none on the fly (cached datasets).
- Training: warmup ratio 0.25 to avoid NaN.
- Inference: single model.
- Reported effects: 0.407 without LM, 0.396 public with n-gram.
- Did not work: extra fine-tuning steps (overfit).

#### Rank 22, This team started loafing (448119)
- Front end: denoisers: UVR ran out of time, facebookresearch denoiser about 0.01 worse, CleanUNet about 0.005 worse.
- Model: Wav2Vec2ForCTC continued from Kaggle dataset `nischaydnk/bengali-wav2vec2-finetuned`.
- Tokenizer: not stated.
- Decoder: 6-gram KenLM on `mbmmurad/lm-no-punc`; fixed missing `</s>` in YellowKing ARPA; Optuna on example audio: alpha 0.4657, beta 0.8636, beam_width 768.
- Data: Common Voice 13 Bengali normalized train split, 20,000 samples, ~700 for validation.
- Text + punctuation: xashru model on its own data (3 marks `, । ?`), then retrained on OSCAR-derived data with 7 marks (comma, dari, question mark, exclamation, hyphen, double quote, colon), 6 epochs.
- Augmentation: pixabay noise, pitch shift, time stretch: hurt (0.397 to 0.415).
- Training: 10 epochs, lr 4e-5, warmup 600, wd 0.01, fp16, cosine.
- Inference: logit-weighted ensemble 0.7 / 0.2 / 0.1 of three models trained on the same data.
- Reported effects: fine-tune 0.445 to 0.434 (local WER 0.15); `</s>` fix 0.445 to 0.422; 6-gram +0.001; 3-mark punctuation 0.422 to 0.400; with fine-tuned ASR 0.397; 7-mark punctuation 0.393 to 0.387; ensemble +0.001.
- Did not work: augmentation, denoisers, a 15 GB-corpus KenLM (worse, cause unknown).

#### Rank 23, HuBERT (448343)
- Front end: not stated.
- Model: final `shahruk10/wav2vec2-xls-r-300m-bengali-commonvoice` (also screened LegolasTheElf 1b, arijitx models, tanmoyio, IndicWav2Vec, Umong MMS-1b, kabir5297, bayartsogt, jonatasgrosman English XLSR-53, xls-r-1b/2b from scratch). Final weights https://huggingface.co/Aspik101/shahruk10_checkpoint-360_2444.
- Tokenizer: not stated.
- Decoder: 5-gram KenLM on comp data + IndicCorp V1+V2.
- Data: step 1 data with WER < 80 (YellowKing-scored), MADASR, google/fleurs, streamed (~20 h); step 2 trained on the competition `examples/` folder.
- Text + punctuation: punctuation model tried, did not transfer.
- Augmentation: not stated.
- Training: HF Trainer with IterableWrapper streaming.
- Inference: not stated.
- Reported effects: ~0.424 after step 1; 0.404 after examples-folder training with KenLM.
- Did not work: `1-800-BAD-CODE/xlm-roberta_punctuation_fullstop_truecase` (expected ~0.02, failed on test), Qwen-7B-Chat typo correction, indicparser grapheme parsing, stacking logits, BanglaConformer for punctuation.

#### Rank 24, Bayartsogt Yadamsuren (450606)
- Front end: not stated.
- Model: `facebook/wav2vec2-xls-r-300m`.
- Tokenizer: not stated.
- Decoder: KenLM 5-gram (16 GB) on IndicCorpV2 + Bengali Hate Speech Dataset.
- Data: competition data (filtered) + MadASR2023 + OpenSLR53.
- Text + punctuation: xashru punctuation restoration.
- Augmentation: `audiomentations.AddBackgroundNoise` with AudioSet "Bollywood Music", "Applause", "Theme Music".
- Training: custom dataset class reading files in `__getitem__` (fix for "No space left on device"); code https://github.com/bayartsogt-ya/bengali-speech-2023.
- Inference: https://www.kaggle.com/code/bayartsogtya/submit-to-restore-punctuation/notebook; chunk_length_s not tuned (regret).
- Reported effects: 0.475 on valid-only data vs 0.421 on filtered train + valid + MadASR + OpenSLR53; public/private correlation across own submissions 0.9908.
- Did not work: not stated (lessons only).

#### Rank 31, AudioAlchemists (448030)
- Front end: DeepFilterNet and SpeechBrain sepformer-wham tried in inference and training; no gain ("distorted the speech a little bit").
- Model: `ai4bharat/indicwav2vec_v1_bengali`.
- Tokenizer: not stated.
- Decoder: 5-gram LM on competition sentences + banglanmt + IndicCorp_V2.
- Data: comp data with MOS >= 2 (host metadata), random split over train+valid, 95% for training; + OpenSLR53, OpenSLR37, TTS dataset.
- Text + punctuation: none (xashru OOM; T5 punctuation no gain).
- Augmentation: reverberation, speed perturbation, volume perturbation 0.125x to 2.0x, background noise from the example audios (slight gain).
- Training: not stated.
- Inference: not stated.
- Reported effects: whole comp data worse than best public notebook (0.445); filtered + external 0.430.
- Did not work: punctuation model, speech enhancement.

#### Rank 40, BengalX (450531)
- Front end: drop audio < 1 s.
- Model: Indic wav2vec2 pretrained (exact id not stated).
- Tokenizer: not stated.
- Decoder: arijitx Indic pretrained KenLM.
- Data: host metadata, yellowking_preds vs google_preds "wer = 90% similar", then mos_pred > 2; ~100k+ samples; no external data.
- Text + punctuation: xashru with xlm-roberta-base fine-tuned on comp data, classes O, COMMA, PERIOD, QUESTION; spell correction via Tawkat Bengali-Spell-Checker repo.
- Augmentation: noise, background mixing, speed up/down, SpecAug, sampling-rate changes.
- Training / inference / effects: not stated.
- Did not work: not stated.

#### Rank 41 (unattached), arunodhayan (448020)
- Front end: not stated.
- Model: `wav2vec2-large-960h-lv60-self` (English) as pretrained model.
- Tokenizer: not stated.
- Decoder: 6-gram KenLM on comp training data + external text.
- Data: competition data, Common Voice, FLEURS, "Bn data".
- Text + punctuation: post-processing map joining split conjuncts (e.g. "ক ষ" to "ক্ষ", 15 rules).
- Augmentation: speed (default factors 0.9, 1.0, 1.0), volume 0.125 to 2.0, reverb, noise (probabilities not stated).
- Training: first Common Voice + FLEURS + Bn, then 10% and 20% of comp data; warmup every 4000 steps, lr 5e-5 and 3e-5.
- Inference / effects / did not work: not stated.

#### Rank 44, yulik-norman-owen (450635)
- Front end: not stated.
- Model: from Kaggle dataset `takanashihumbert/bengali-ex002` (wav2vec v1 bengali training notebook).
- Decoder: tuned decoding parameters (values in their inference notebook, not in text).
- Data: competition data only, one-tenth per round; Colab Pro+.
- Text + punctuation: none (no compute).
- Augmentation: HighLowPass, noise, PitchShift.
- Training: alternate freezing feature extractor (warmup lr 2e-5) and feature encoder (lr 6e-6), bs 1.
- Reported effects: after three-fifths of the data, public 0.42 / private 0.503.
- Did not work: not stated.

#### Rank 57, Overfitting Butter Chicken (451471)
- Front end: kept clips of 18 to 20 s (OOM at validation).
- Model: `ai4bharat/indicwav2vec_v1_bengali`, 2 epochs.
- Decoder: KenLM 3-gram (beat 4- and 5-gram) on comp train+valid text + Google FLEURS.
- Data: 80% of train split + 96% of valid split, random; fed in small partitions, enlarged when LB stopped improving.
- Text + punctuation: strip `string.punctuation` + curly quotes, bnunicodenormalizer per word (multi-threaded); no punctuation model.
- Augmentation: raising mask_time_prob / mask_feature_prob gave no gain.
- Training: not stated beyond above. Code https://github.com/malaysia-ai/bengali.ai-stt-competition.
- Reported effects: not stated numerically.
- Did not work: facebook/mms-1b, wav2vec2-large-xlsr-53, whisper-small, conformer-rnn-t, adding FLEURS, longer training (CV stopped tracking LB).

#### Rank 66, team "-" (450572)
- Model: `ai4bharat/indicwav2vec_v1_bengali`, 3 epochs.
- Decoder: LM from `arijitx/wav2vec2-xls-r-300m-bengali`.
- Data: SLR53, SLR37, Common Voice 13, random 0.3 of comp train split, 0.85 of comp valid split.
- Text + punctuation: none ("lack of time").
- Augmentation: volume and noise, did not work.
- Front end / training / inference / effects: not stated.
- Did not work: other checkpoints, augmentations; CV did not correlate with LB.

#### Rank 67, Shobdo (448118)
- Model: public `nischaydnk` wav2vec2 fine-tune notebook model.
- Decoder: own n-gram via pyctcdecode/KenLM (notebook "build-an-n-gram-with-kenlm-macro").
- Data / text: bnunicodenormalizer + csebuetnlp normalizer; standalone "ঃ" replaced by colon; punctuation removed for LM.
- Reported effects: public 0.445 to 0.436, private 0.534 to 0.515.
- Did not work: XLS-R and MMS from scratch on 30k CV13 samples (MMS 1B "works quite well" for low resource but non-commercial).
- Front end / augmentation / training / inference: not stated.

#### Rank 75 (unattached), vaishsnavii (451204)
- Model: Wav2Vec2ForCTC (checkpoint not stated) + KenLM via pyctcdecode.
- Front end: librosa loading.
- Decoder: `decode_beams` beam_width 512.
- Inference: autocast fp16; postprocess bnorm per word and append `।` if no sentence-final mark.
- Data / training / effects / did not work: not stated.

#### Rank 78 (unattached), pritamsinha23 (450682)
- Model: fine-tuned Kaggle dataset `takanashihumbert/bengali-ex006` on a small data portion (no GPU).
- Decoder: 5-gram model.
- Everything else: not stated.

#### Rank 81, Yash Goel (450502)
- Model: takanashihumbert wav2vec v1 bengali training notebook; data `umongsain/common-voice-13-bengali-normalized`.
- Training: lr 1e-4, 15 epochs.
- Decoder: Optuna params alpha 0.38027, beta 0.05400, beam_width 1024.
- Reported effects: public 0.432 / private 0.518 and 0.435 / 0.518.
- Other fields: not stated.

#### Rank 90, samson (447969)
- Model: Bengali-pretrained wav2vec2 (takanashihumbert notebook); feature extractor and encoder frozen.
- Training: cosine, wd 0.01, 3 epochs, per-device bs 2, grad accum 8, fp16, lr 1e-5, warmup ratio 0.1; 16 h on 10% of train data.
- Decoder: beam_width 2048.
- Reported effects: beam 2048 +0.003 public and private; inference ~8 h of the 9 h limit.
- Other fields: not stated.

#### Rank 92, KhanhVD (451543)
- Model: `arijitx-full-model/wav2vec2-xls-r-300m-bengali`, 1 epoch.
- Data: small comp subset, drop < 1 s; punctuation removed, normalized.
- Augmentation: BackgroundNoise, Gain.
- Decoder: public 5-gram LM (arijitx).
- Other fields: not stated.

#### Rank 119, Abheeshth Mishra (451721)
- Model: goelyash public notebook, parameters from dangnguyen97's "LB 0.443" decoding notebook.
- Reported effects: from-scratch training to 40k steps ~0.440.
- Did not work: from-scratch training, own 5-gram.
- Other fields: not stated.

#### Rank 250, Tushar Talukder (450522)
- Model: `ai4bharat/indicwav2vec_v1_bengali` on Kaggle free GPU, checkpoints chained across 12 h kernels three times.
- Data: 30k random train + 2k valid samples, normalized labels.
- Text + punctuation: rule: append `।`, or `?` if sentence starts with কি, কী, কেন, কিভাবে, কবে, কখন.
- Decoder: 5-gram LM.
- Other fields: not stated.

#### Rank 273, Jainam213 (448504)
- All negative results: spectrograms with image models ("nothing worked"), inference-time noise reduction (worse), linear probe instead of fine-tuning (half-implemented). No final pipeline details.

#### Rank 699, Saeideh Mousavi (451281)
- Front end: librosa.util.normalize.
- Model: OpenAI Whisper-small.
- Augmentation: librosa pitch_shift, time_stretch, MUSAN noise, MUSAN music, applied randomly.
- Training: up to 200,000 steps, lr 1e-5, bs 12, 12 GB RTX 3080 Ti, HF trainer.
- Data: no cleaning (author's regret).
- Reported effects: augmentation "did not help a lot".
- Decoder / inference: not stated.

### Cross-cutting notes for drafters

- **Label cleaning was the decisive lever, done by every top-10 writeup**: 1 (iterative WER < 15% pseudo-label filter on external corpora), 2 (drop top-10% WER), 3 (valid-split model, keep WER < 0.75, ~70%), 4 (keep best 70%), 5 (MOS + WER < 0.5; fixed CV/LB divergence), 7 (chars/sec + CER > 0.6), 10 (host metadata rule). Most used the host-released quality metadata.
- **Two architecture camps**: Whisper-medium seq2seq without an n-gram LM (1, 10) vs wav2vec2 CTC + KenLM (2, 3, 4, 5, 7, 11). IndicWav2Vec was the default CTC backbone (2, 3, 5, 7); xls-r-1b at 4 and in 5's ensemble. Whisper won, and its decisive enablers were a Bengali tokenizer (speed) and correct long-form chunking (1: chunk 20.1 s; 10: > 30 s / 448-token handling worth 0.05 LB).
- **Punctuation restoration was worth 0.01 to 0.035 WER**: 1 (~0.035, MuRIL x4), 3 (> 0.030, XLM-R), 5 (~0.02, XLM-R-large), 7 (0.012 via vocab trick), 2 and 11 (models, no number). Reason: the metric scores raw punctuated sentences.
- **Length matching**: build longer training clips by merging/concatenation (1: ~70k merged long audios, public ~0.380 to ~0.370; 2: concat augment; 4: concat composite aug; 10: paired audios).
- **CTC ensembles need non-logit fusion**: logit averaging fails because CTC alignments differ (5, 7). Fixes: hidden-state concatenation + new encoder (5, -0.011 public), KenLM-score sentence selection (7, -0.006 to -0.008). 1st place ensembled only the punctuation models.
- **Denoising is mostly negative**: helped only 3 (Demucs +0.003, gated +0.001); failed at 4 (DeepFilterNet), 7 (DeepFilterNet), 11 (FAIR Denoiser, CleanUNet).
- **Kaggle RAM, not the 9 h limit, constrained LMs**: 5 (pyctcdecode RAM leak, pruned 5-gram), 11 (13 GB limit, trimmed 4-gram, ARPA over BIN +0.007), 7 (22 GB .bin, fit reported). Time limit mattered for Whisper beam width (1).
- **External audio split the field**: 1 and 2 used large external sets (OpenSLR, MadASR, Shrutilipi, Kathbath, ULCA, TTS, YouTube); 3 and 4 used only competition audio and 4 found external data did not help.

### UNVERIFIED items in this section: 3

- Reason for the ktr ("8th" titled, private 7) and DarioAr ("11th" titled, private 10) rank mismatches; the LB cleanup in the host recap is a plausible but unconfirmed cause (counted as 1 item).
- Interspeech 2023 venue of the OOD-Speech paper (only the Kaggle data page says so; arXiv lists none).
- Winner of the $3,000 Bangladeshi student prize: not found in any source read.

## Brain-to-text '25 (`brain-to-text-25`)

### Facts

| Field | Value |
| --- | --- |
| Segment / host | Kaggle Community competition hosted by Nick Card (API hostName), UC Davis Neuroprosthetics Lab (abstract); prizes funded and paid by Blackrock Neurotech (Prizes page) |
| Start | 2025-07-07 (API dateEnabled) |
| Final deadline | 2025-12-31 11:59 pm PST = 2026-01-01 07:59 UTC (Description timeline; API deadline). No separate entry/merger deadline is given on the pages on file |
| Prize paperwork | Prize candidates had until 2026-01-31 to submit a one-page summary plus reproduction code; "Winners will be chosen and then announced in February 2026" (Description timeline). These summaries are private to the organizers |
| Teams / competitors / submissions | 463 teams, 576 competitors, 3,248 submissions (API); host confirms "576 competition entrants" (topic 665483). Private LB file has 466 rows |
| Prizes | $9,000 (API): 1st $5,000, 2nd $3,000, Most Innovative Approach $1,000 (Prizes page). Eligibility requires the one-page summary and code |
| Metric | Aggregate WER over the 1,450 test sentences: summed word-level edit distance over all sentences divided by total words in all references (not a per-sentence mean). Words = space-separated tokens; a word is correct only if every character matches, including apostrophes ("don't"); punctuation is not evaluated and should be omitted (Evaluation page) |
| Submission | CSV with `id`, `text`; ids 0 to 1449 in chronological order by session, block, trial (Evaluation page) |
| Data | 10,948 sentences from one participant (T15, man with ALS) in Card et al. 2024 NEJM; 45 sessions over 20 months; 512 features per 20 ms bin (threshold crossings at -4.5 RMS + spike-band power) from 256 electrodes on four 64-electrode arrays in speech motor cortex (ventral 6v, area 4, 55b, dorsal 6v); train/val labelled with sentence and phoneme sequence; test unlabelled. Corpora mixed per block: 50-word vocabulary, Switchboard, OpenWebText2, Harvard sentences, custom high-frequency, random-word sentences; attempted vocalized (~30 wpm) or attempted silent (~50 wpm), strategy labels withheld (data page) |
| Rule of note | Models may not be told which corpus a test sentence came from; automatic corpus detection is allowed; violating entries are "not eligible for prize money" (Description) |
| Baseline | RNN phoneme decoder + n-gram LM + LLM rescoring, 6.70% WER on test (Description; github.com/Neuroprosthetics-Lab/nejm-brain-to-text) |
| Inference limit | None. Not a code competition: offline CSV upload. API maxCpuRuntimeMinutes and maxGpuRuntimeMinutes are both None and there is no Code Requirements page on file. Entrants could use any compute and any size LM/LLM offline |
| Public / private split | 1/3 public, 2/3 private (Evaluation page; API leaderboardPercentage = 33) |
| Team size / daily subs | max 10 / 5 per day (API) |
| Predecessor | Brain-to-Text '24 on EvalAI (challenge 2099), participant T12, 128 speech-motor + 128 IFG electrodes, 12,100 Switchboard sentences; Kaggle abstract: WER reduced "from 11.06% to as low as 5.77%" |

### Final private leaderboard, top 10

Scores are WER fractions (0.01537 = 1.537%).

| Rank | Team | Private | Public rank (score) | Writeup |
| --- | --- | --- | --- | --- |
| 1 | Infera-Neuro (engenious, siavrez, zahrajahanshiri) | 0.01537 | 1 (0.01363) | no public writeup found |
| 2 | EPFL-INL (mahsa1, jinhanliu, brain2text25) | 0.01663 | 2 (0.01393) | no public writeup found |
| 3 | BIT (braintotext) | 0.01773 | 6 (0.01757) | no Kaggle writeup; method public as the BIT paper, arXiv 2511.21740 (see below) |
| 4 | Tether Evo Engineers (moeinkhajehnejad) | 0.01867 | 4 (0.01666) | no public writeup found (press release only, no method) |
| 5 | Tether Evo (tommasoboccato, gladyon) | 0.01930 | 5 (0.01727) | no public writeup found |
| 6 | meandhow | 0.02244 | 7 (0.02181) | no public writeup found |
| 7 | DataMogger (heyyousum, rayanrahmanx, belle9999, kylechhui, anticlanker) | 0.02997 | 3 (0.01636) | [7th place solution: Mamba + GRU + KenLM](https://www.kaggle.com/competitions/brain-to-text-25/writeups/7th-place-solution-mamba-gru-kenlm-with-cod) |
| 8 | first-token-45 | 0.03091 | 13 (0.03393) | no public writeup found |
| 9 | sean sfn | 0.03138 | 12 (0.03393) | no public writeup found |
| 10 | Kord (5 members) | 0.03609 | 8 (0.02575) | no public writeup found |

- Biggest fall: DataMogger public 3 to private 7 (down 4), WER 1.636% to 2.997% (+1.36 points, nearly doubling); the writeup does not explain it. Biggest rise in the top 10: BIT public 6 to private 3 (up 3) with an almost unchanged score (1.757% to 1.773%).
- Into the top 10 from outside: first-token-45 (13 to 8, up 5) and sean sfn (12 to 9, up 3). Out: Dion Chen 9898 (public 10 to private 12) and the public-rank-9 team (not among the private top 15 rows on file; identity not in the facts file).
- The top two held their places with a small gap (private 1.537% vs 1.663%, 0.126 points); public-to-private degradation was 0.17 to 0.27 points for ranks 1 to 2 but near zero for BIT.

### All published writeups (4 writeups found)

| Private rank | Team | Title / URL | One-line key idea |
| --- | --- | --- | --- |
| 3 | BIT (Yizi Zhang, Linyang He et al., Columbia / Stanford) | Paper, not a Kaggle writeup: "A cross-species neural foundation model for end-to-end speech decoding", arXiv 2511.21740 (ICLR 2026), https://arxiv.org/abs/2511.21740; code https://github.com/yzhang511/bit | Transformer encoder pretrained by masked modeling on 367 h of human+monkey Utah-array data, fine-tuned with CTC to phonemes, 5-gram LM; 29 seed models merged by a fine-tuned GPT-4. Team-to-paper match: the paper reports "On the '25 public leaderboard, BIT Cascaded + Ensemble leads with 1.76% WER", equal to team BIT's public 0.01757, and links the Kaggle leaderboard |
| 7 | DataMogger | [7th place solution: Mamba + GRU + KenLM (with code)](https://www.kaggle.com/competitions/brain-to-text-25/writeups/7th-place-solution-mamba-gru-kenlm-with-cod); Medium https://medium.com/@jackson3b04/7th-place-solution-mamba-gru-kenlm-with-code-brain-to-text-25-00f1c69dcd0d (fetch failed); GitHub https://github.com/greentree327/brain-to-text-mamba-decoder | SoftWindow Bi-Mamba + GRU ensemble, custom flashlight-compiled 4-gram KenLM in small RAM, confidence-gated Mistral-7B rescoring ("LISA") + TTA |
| 4 and 5 | Tether Evo Engineers, Tether Evo | Press release, not a writeup: https://tether.io/news/tether-evo-scores-top-5-in-global-ai-benchmark-for-brain-to-text-ai-challenge/ (2026-02-12) | "By securing a fourth-place finish"; only design goals ("local execution, robustness to noisy inputs, and efficient representation"); no architecture, LM or WER |
| 356 | Skala Hamasaed Fatah | [Transformer-based Decoding with 1D-Upsampling](https://www.kaggle.com/competitions/brain-to-text-25/writeups/transformer-based-decoding-with-1d-upsampling) | 4-layer, 8-head Transformer encoder + ConvTranspose1d upsampling + CTC; private 0.99984 (effectively 100% WER) |

Not a competition entry but uses the benchmark: Zamora Vera and Gonzalez-Lopez, "Phoneme- vs. Character-Level Targets and Selective State-Space Models for Intracortical Brain-to-Text", arXiv 2607.26751 (via a bciintel.com summary, not opened): phoneme GRU 12.62% PER / 21.19% WER; Mamba hybrids "competitive but unable to surpass the recurrent baseline". BrainWhisperer, arXiv 2603.13321, reports results on the '25 splits (search snippet only).

### Decision logs, ranks 1 to 3

#### 1st: Infera-Neuro (engenious, siavrez, zahrajahanshiri)
No public writeup found. No Kaggle writeup or topic by any member (checked the 45-topic forum list), no paper or repo found by web search for the team name or for "Siavash Rezazadeh / Zahra Jahanshiri / Masoud Farivar brain-to-text". Their method exists only in the private one-page summary submitted to the organizers for the prize. Decision log: not possible.

#### 2nd: EPFL-INL (mahsa1, jinhanliu, brain2text25)
No public writeup found. Web search for Jinhan Liu / Mahsa Shoaran brain-to-text papers returned nothing. Decision log: not possible.

#### 3rd: BIT (braintotext)
Source: arXiv 2511.21740 v5 (13 May 2026, "Published as a conference paper at ICLR 2026"), Zhang, He, Fan, Liu, Yu, Le, Li, Linderman, Duncker, Willett, Mesgarani, Paninski. The paper is a research paper, not a competition writeup; the rows below are its stated reasoning, mapped onto the competition entry.

Summary: BIT is a transformer neural encoder that embeds 20 ms bins of threshold crossings and spike-band power into multi-bin time patches, pretrained with self-supervised time-patch masking (MSE reconstruction, subject-specific linear read-in/read-out) on 367 h of human and monkey Utah-array recordings across speech and arm tasks. It is fine-tuned to phonemes with a linear CTC head. Two decoders: cascaded (phoneme logits into a 5-gram LM, re-scored with OPT) and end-to-end (audio-LLM Aero1-Audio 1.5B with LoRA, MLP projector, contrastive neural/text alignment). The '25 Kaggle entry that scored best was "BIT Cascaded + Ensemble": 29 seed-varied fine-tuned encoders, with a fine-tuned GPT-4 merging their phoneme and sentence outputs.

| # | Observation | Hypothesis | Experiment | Evidence | Decision | Quote |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Transformers need large datasets; prior transformer decoders (Feghhi et al.) used no large-scale pretraining | Pretraining a transformer encoder at scale beats RNNs and from-scratch transformers | SSL masked modeling on 367 h cross-species, cross-task Utah-array data; compare BIT-All, BIT-Human, BIT-TFS (from scratch), RNN | Pretrained variants beat BIT-TFS and RNN on attempted speech (Fig. 2A, numbers not extracted); on '24 single model 6.35% vs previous best 7.98% | Use pretrained BIT-All encoder | "we hypothesize that combining transformerbased neural encoders with large-scale pretraining could further improve decoding performance" |
| 2 | Pretraining with heavy augmentation already curbs overfitting | Time masking no longer needed at fine-tune | Remove time-masking module during CTC fine-tuning | not stated | Removed | "the time masking module is removed, since pretraining with extensive data augmentations has already mitigated overfitting" |
| 3 | '24 lessons: top entries all used ensembling with LLM merging | Seed ensemble + fine-tuned LLM merger lowers WER | '25: 29 encoders with different seeds on T15, fine-tuned GPT-4 merges phoneme + sentence outputs ('24 used 10 models + GPT-3.5) | '25 public 1.76% (Kaggle: public 0.01757, private 0.01773, private rank 3); '24 ensemble 5.10% vs prior 5.68% | Submitted as the main entry | "We fine-tune GPT-4 to merge the phoneme and sentence outputs from these 29 models." |
| 4 | Cascaded decoders give lowest WER but are not differentiable | End-to-end audio-LLM decoder narrows the gap | Aero1-Audio 1.5B (and Qwen text LLMs, Qwen2-Audio-7B) with contrastive alignment | '25 public: end-to-end + ensemble 7.76% vs cascaded + ensemble 1.76% | Cascaded remained the leaderboard-best; end-to-end reported as a separate entry | "On the '25 public leaderboard, BIT Cascaded + Ensemble leads with 1.76% WER, while BIT End-to-End + Ensemble achieves 7.76%." |
| 5 | LLM choice for end-to-end | Audio-pretrained LLMs suit neural "audio-like" input | Compare text vs audio LLMs of similar size | Aero1-Audio 1.5B "consistently achieving the best results" (Fig. 3C to D) | Aero1-Audio 1.5B | "for models of comparable size, audio-based LLMs outperform text-based LLMs in decoding" |

Note: the paper says BIT "leads" the '25 public leaderboard at 1.76%; the final Kaggle public LB has BIT 6th, with Infera-Neuro at 1.363% public, so that statement reflects an earlier snapshot. Links: code https://github.com/yzhang511/bit; paper https://arxiv.org/abs/2511.21740.

### Ranks 4 to 10 scorecards

| Rank | Team | Scorecard |
| --- | --- | --- |
| 4 | Tether Evo Engineers | no public writeup found. Tether press release (2026-02-12) claims fourth place "among over 466 participants" and "twice in the top five" (ranks 4 and 5); no method details |
| 5 | Tether Evo | no public writeup found (see rank 4 press release) |
| 6 | meandhow | no public writeup found |
| 7 | DataMogger | **Encoder**: hybrid ensemble of "SoftWindow Bi-Mamba" (bidirectional Mamba2 per README, 3-layer input compression, heavy dropout, SSM parameters biased to short-term memory) and GRU (orthogonal init per README). **Drift handling**: day-specific linear transforms; custom "Temporal Consistency Loss" minimizing differences between adjacent day matrices. **LM**: custom flashlight decoder compiled with `kTrieMaxLabel=14`, 4-gram KenLM in "19GB RAM" vs ~300 GB 5-gram baseline (writeup; README says 14 GB, corpus "Wiki + Switchboard + News"). **Inference ("LISA")**: logit averaging within model families; normalized n-gram score gate at -3.76: at or above goes to Mistral-7B rescoring, below bypasses the LLM "to avoid hallucinations on random sequences"; batched TTA on high-confidence predictions. **Compute**: single A100 on Colab. **Problem stated**: "severe overfitting (0.0 training loss vs high validation loss)". **Ensemble size**: not stated. **Val / CV numbers**: not stated. **What did not work**: not stated. **Public 3 to private 7 drop**: not explained |
| 8 | first-token-45 | no public writeup found |
| 9 | sean sfn | no public writeup found |
| 10 | Kord | no public writeup found (a member, okordo, asked in topic 665269 whether winning methods would be shared) |

### Organizer recap and papers

- **Host topic 665483** (notnickc, 2026-01-01): thanks the 576 entrants; organizers will contact candidate winners "to ensure that their solutions comply with the rules and to identify the most innovative approach". Comments: on 2026-04-17 an entrant (Márton) wrote he "couldn't find the announcement anywhere" and asked whether the ~0.01 WER entries followed the rules; on 2026-04-25 another entrant replied with a LinkedIn link to Nick Card's post "im-excited-to-announce-the-official-winners" (activity id 7437261193381277696, which decodes to 2026-03-10 UTC).
- **Host topic 665269** (okordo question, 2025-12-31): host reply: "Maybe! It depends what the entrants would like to do. We could potentially write a "lessons learned from Brain-to-text '25" whitepaper, as was done for the previous version of the competition." No such whitepaper found as of 2026-12-08.
- **Official winners announcement**: published 2026-03-10 on X (@NS_Card) and LinkedIn, i.e. later than the "February 2026" in the rules. Neither page could be fetched (X returned 402/451, LinkedIn reset). A web-search result summary of the X post reads: 1st Zahra Jahanshiri, Masoud Farivar, Siavash Rezazadeh; 2nd Jinhan Liu, Mahsa Shoaran; 3rd Yizi Zhang; honorable mention Tommaso Boccato, Moein Khajehnejad, Michal Olak, Matteo Ferrante. This matches the private LB: Infera-Neuro (siavrez, zahrajahanshiri) 1st, EPFL-INL (jinhanliu, mahsa1) 2nd, BIT (Yizi Zhang is the BIT paper's first author) 3rd, and Tether Evo / Tether Evo Engineers members (tommasoboccato, moeinkhajehnejad) as honorable mention. Whether "3rd" or the honorable mention corresponds to the $1,000 Most Innovative Approach prize is not stated. **UNVERIFIED** (secondary search snippet; the post text itself was not read).
- **Brain-to-Text '24 context**: "Brain-to-Text Benchmark '24: Lessons Learned", Willett, Li, Le, Fan, Chen, Shlizerman, Chen, Zheng, Okubo, Benster, Lee, Kounga, Buchanan, Zoltowski, Linderman, Henderson, arXiv 2412.17227 (Dec 2024), https://arxiv.org/abs/2412.17227. Competition on EvalAI (https://eval.ai/web/challenges/challenge-page/2099) ended 2024-06-01. Top entries: 1st DConD-LIFT (U. Washington) 5.77% (diphone objective, 10-RNN ensemble merged by fine-tuned GPT-3.5); 2nd TeamCyber 8.26%; 3rd LISA (Benster, Stanford) 8.9%; 4th Linderman Lab 9.22%. The paper cites a 9.7% PyTorch RNN baseline while the Kaggle abstract and IEEE Spectrum cite 11.06% as the starting WER (different baselines). Lessons: "The largest improvements in accuracy were achieved using an ensembling approach"; deep state space models and transformers did not yet beat the RNN. Post-competition, BIT reports 5.10% on '24.
- **Press**: IEEE Spectrum, Elissa Welle, 2025-08-16 (https://spectrum.ieee.org/speech-bci-machine-learning-competition): participant is Casey Harrell, 46, with ALS; UC Davis starting WER 6.7%; prize amounts as above.
- **Dataset paper**: Card et al., "An Accurate and Rapidly Calibrating Speech Neuroprosthesis", NEJM 2024 (https://www.nejm.org/doi/full/10.1056/NEJMoa2314132); data on Dryad https://doi.org/10.5061/dryad.dncjsxm85; baseline code https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text (README fetched: no results or winners listed).
- Brief's CLEF part does not apply.

### Per-writeup technique blocks (all 4 writeups)

Fields: **Neural preprocessing** (normalisation, smoothing, day-specific layers); **Encoder** (type, sizes); **Output units**; **Augmentation**; **LM decoding** (n-gram, LLM rescoring, model names); **Ensembling / LLM merging**; **Training schedule**; **Reported WER effects**; **Did not work**. "not stated" = absent from the source.

#### Rank 3, BIT (arXiv 2511.21740 v5, ICLR 2026; code https://github.com/yzhang511/bit)
- Neural preprocessing: 20 ms bins of threshold crossings and spike-band power grouped into multi-bin time patches ("Following Feghhi et al. (2025), we group every Tpatch time bins into a patch"); subject-specific linear read-in and read-out layers; normalisation/smoothing not stated in the text extracted.
- Encoder: transformer, pretrained by self-supervised time-patch masking with MSE reconstruction on 367 h of human and monkey Utah-array recordings (speech and arm tasks); variants BIT-All (all data), BIT-Human, BIT-TFS (from scratch), BIT-Cross-Task-Only. Layer counts and widths not extracted (in appendix).
- Output units: phonemes plus blank via a linear classifier with CTC loss; for end-to-end, phoneme CTC kept as an intermediate target while the audio-LLM predicts sentence tokens with cross-entropy.
- Augmentation: masking during pretraining; time masking removed at fine-tune because pretraining "with extensive data augmentations has already mitigated overfitting".
- LM decoding: cascaded = phoneme logits into a 5-gram LM, hypotheses re-scored with OPT; end-to-end = Aero1-Audio 1.5B (audio-extended Qwen2.5-1.5B) with LoRA on attention and feed-forward linear layers, shallow MLP projector, contrastive neural/text alignment, prompt "decode the above neural activity into an English sentence:". Also compared Qwen2.5-1.5B, Qwen2.5-7B, Qwen3-0.6B, Qwen3-1.7B, Qwen2-Audio-7B.
- Ensembling / LLM merging: '25: 29 encoders with different seeds, each fine-tuned on T15; fine-tuned GPT-4 merges their phoneme and sentence outputs. '24: 10 encoders + fine-tuned GPT-3.5. All other leaderboard entries single model, single seed.
- Training schedule: hyperparameters chosen by initializing 30 models with optimizer hyperparameters sampled from ranges and keeping the best on validation (Appendix Q to R); exact values not extracted.
- Reported WER effects: '25 public LB cascaded + ensemble 1.76% (Kaggle BIT public 0.01757, private 0.01773); end-to-end + ensemble 7.76%. '24: single cascaded 6.35% vs prior best 7.98%; ensemble 5.10% vs prior 5.68%; end-to-end 24.69% to 10.22%. Audio-LLMs beat text LLMs of comparable size.
- Did not work: not stated as such; end-to-end still trails cascaded.

#### Rank 4 and 5, Tether Evo Engineers / Tether Evo (press release, 2026-02-12)
- All technique fields: not stated. Only stated goals: "local execution, robustness to noisy inputs, and efficient representation"; task restated as converting "256 channels of raw neural activity into clear, fluent text without precise time-alignment data".
- Reported WER effects: none; claims a fourth-place finish and "twice in the top five".

#### Rank 7, DataMogger (665412; GitHub https://github.com/greentree327/brain-to-text-mamba-decoder)
- Neural preprocessing: day-specific linear transformations for electrode drift (README); "Temporal Consistency Loss" minimizing the difference between adjacent day matrices (writeup); normalisation/smoothing not stated.
- Encoder: SoftWindow Bi-Mamba (bidirectional Mamba2 per README, "3-layer input compression with heavy dropout", SSM parameters biased toward short-term memory) plus GRU (orthogonal weight init per README); hidden sizes and dropout values not stated.
- Output units: not stated in writeup (CTC phoneme decoding implied by the n-gram pipeline but not stated).
- Augmentation: not stated.
- LM decoding: custom flashlight decoder compiled with `kTrieMaxLabel=14`; 4-gram KenLM in "19GB RAM" vs ~300 GB 5-gram baseline (README says 14 GB; corpus "Wiki + Switchboard + News"); Mistral-7B rescoring only when normalized n-gram score >= -3.76, else greedy/n-gram output.
- Ensembling / LLM merging: logit averaging within model families (Mamba, GRU), "LISA" routing; batched test-time adaptation on high-confidence predictions; ensemble size not stated.
- Training schedule: single A100 on Colab; epochs, lr not stated; "severe overfitting (0.0 training loss vs high validation loss)".
- Reported WER effects: private 0.02994 per README (LB 0.02997); public 0.01636; no per-component numbers.
- Did not work: not stated.

#### Rank 356, Skala Hamasaed Fatah (665515)
- Neural preprocessing: Z-score normalization.
- Encoder: 4-layer Transformer encoder, 8-head attention; ConvTranspose1d temporal upsampling before CTC.
- Output units: character sequences with CTC loss.
- Augmentation / LM decoding / ensembling: not stated (no LM mentioned).
- Training schedule: AdamW; other values not stated.
- Reported WER effects: public rank 389 (1.00000) to private rank 356 (0.99984); the writeup's "score of 0.9" does not match the LB.
- Did not work: not stated. Notebook https://www.kaggle.com/code/skalahamasaedfatah/brain-to-text-skala.

### Cross-cutting notes for drafters

- **The top of the board is almost entirely undocumented.** Of the top 10, only rank 7 posted a writeup and only rank 3 has a public method (a paper). Ranks 1 and 2, the prize winners, described their methods only in private one-page summaries. Any drafter claim about "how the winners did it" beyond rank 3 would be fabrication.
- **The scale of improvement is the story**: baseline 6.70% to winning 1.537% private WER, about a 4.4x reduction (computed), vs '24's 11.06% to 5.77%.
- **Seed-ensemble + LLM merger is the documented recipe**: BIT (rank 3, 29 encoders + fine-tuned GPT-4), DataMogger (rank 7, logit averaging within model families + gated Mistral-7B), and all three '24 top teams.
- **Cascaded phoneme decoding still beats end-to-end**: BIT's own '25 public numbers are 1.76% cascaded vs 7.76% end-to-end.
- **Random-word sentences break LM priors**: DataMogger gated LLM rescoring off for low n-gram-confidence sentences; the host explicitly banned telling the model which corpus a sentence came from but allowed automatic detection.
- **Non-stationarity across 20 months is a first-class problem**: day-specific input layers and a temporal-consistency loss (7); BIT cites robustness to drift from cross-session pretraining.
- **No inference limit changed the game vs Kaggle norms**: offline CSV meant GPT-4 merging (3) and Mistral-7B rescoring (7) were legal; the binding constraint teams mention is RAM for n-gram LMs (7: ~300 GB 5-gram unusable on Colab).
- **Shake-up hit the public-LB-tuned pipeline**: DataMogger fell 3 to 7 while BIT's score barely moved (public 1.757%, private 1.773%), consistent with only 483 public sentences (1/3 of 1,450, computed); cause not stated by either team.

### UNVERIFIED items in this section: 3

- Official winners announcement content (X/LinkedIn post, 2026-03-10): read only via a web-search summary; mapping of names to places and to the Most Innovative prize not confirmed from the post itself.
- Identity of the public-rank-9 team that fell out of the top 10 (not in facts file).
- BIT paper Table 2 per-entry '25 WERs other than 1.76% and 7.76% (PDF table text extracted garbled; not used).

