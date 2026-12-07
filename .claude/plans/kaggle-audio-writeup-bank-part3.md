# Kaggle Audio & Speech: Writeup Bank, Part 3 (BirdCLEF 2023, BirdCLEF 2024)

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

## BirdCLEF 2023: Kenya, padded cmAP (`birdclef-2023`)

### Facts

| Field | Value | Source |
| --- | --- | --- |
| Start | 2023-03-07 | (Timeline page; API dateEnabled 2023-03-07T17:37Z) |
| Entry deadline / team merger deadline | 2023-05-17, 23:59 UTC | (Timeline page) |
| Final submission deadline | 2023-05-24, 23:59 UTC | (Timeline page; API deadline) |
| Teams / competitors / submissions | 1,189 teams; 1,397 competitors; 21,519 submissions | (API); overview paper says "1,189 teams and nearly 1,400 competitors, and 21,519 total submissions" |
| Prizes | USD 50,000 total: 15,000 / 10,000 / 8,000 / 7,000 / 5,000 for places 1 to 5; plus optional best working note award, two winners at USD 2,500 each | (Prizes page; API) |
| Host | Cornell Lab of Ornithology (API hostName); co-organized by Chemnitz University of Technology, Google Research, K. Lisa Yang Center for Conservation Bioacoustics, LifeCLEF, NATURAL STATE, OekoFor GbR, Xeno-canto | (API; Description page) |
| Metric | Padded cmAP (API evaluationAlgorithm `buffered_cmAP`): macro-averaged average precision (scikit-learn `average_precision_score`, `average='macro'`). Before scoring, both submission and solution are padded with **5 rows of true positives** (all ones in every class column). This lets species with zero true positives be scored and damps species with very few positives; "even a baseline submission will get a relatively strong score." No threshold needed; no tie rule stated beyond scikit-learn AP. | (Evaluation page) |
| Submission format | One row per 5-second window (`row_id` = `[soundscape_id]_[end_time]`), 264 probability columns | (Evaluation page; data page) |
| Classes / train data | 264 species (eBird codes). Train = short focal recordings from xeno-canto, resampled to 32 kHz, ogg; `train_metadata.csv` with primary/secondary labels, lat/lon, author; eBird taxonomy CSV. Overview paper: "more than 16,900 recordings covering 264 species" | (data page; overview paper) |
| Test data | Hidden; "approximately 200" soundscapes of 10 minutes each, ogg (data page). Overview paper: 191 soundscapes of 10 minutes, recorded west and southwest of Lake Baringo, Baringo County, Kenya; annotated by Francis Cherutich, "10,294 labels for 176 species" | (data page; overview paper) |
| Unlabeled / extra data | No unlabeled soundscapes supplied. "Freely & publicly available external data is allowed, including pre-trained models." Host starter notebook used Google's Bird Vocalization Classifier from Kaggle Models. Past-year test sets were released on Zenodo (overview paper). | (Code Requirements page; Description page; overview paper) |
| Inference limit | CPU notebook <= 120 minutes; GPU submissions disabled (API maxGpuRuntimeMinutes 1); internet disabled | (Code Requirements page; API) |
| Public / private split | 35% public / 65% private (API leaderboardPercentage 35; overview: "two-thirds of the test data was used for the private leaderboard") | (API; overview paper) |
| Limits | Max team size 5; 5 submissions per day | (API) |

### Final private leaderboard, top 10

| Rank | Team | Private | Public rank (score) | Writeup |
| --- | --- | --- | --- | --- |
| 1 | Volodymyr | 0.76392 | 2 (0.84444) | [1st place: Correct Data is All You Need](https://www.kaggle.com/competitions/birdclef-2023/writeups/volodymyr-1st-place-solution-correct-data-is-all-y) |
| 2 | griffith (honglihang, Lihang Hong) | 0.76369 | 3 (0.84292) | [2nd place: SED + CNN with 7 models ensemble](https://www.kaggle.com/competitions/birdclef-2023/writeups/griffith-2nd-place-solution-sed-cnn-with-7-models-) |
| 3 | adsr (Mario Lasseck) | 0.76309 | 1 (0.84735) | [3rd place: SED with attention on Mel frequency bands](https://www.kaggle.com/competitions/birdclef-2023/writeups/adsr-3rd-place-solution-sed-with-attention-on-mel-) |
| 4 | atfujita | 0.75688 | 4 (0.84096) | [4th place: Knowledge Distillation Is All You Need](https://www.kaggle.com/competitions/birdclef-2023/writeups/atfujita-4th-place-solution-knowledge-distillation) |
| 5 | Yevhenii Maslov | 0.75498 | 5 (0.83847) | [5th place solution](https://www.kaggle.com/competitions/birdclef-2023/writeups/yevhenii-maslov-5th-place-solution) |
| 6 | anonamename | 0.75384 | 10 (0.83391) | [6th place: BirdNET embedding + CNN](https://www.kaggle.com/competitions/birdclef-2023/writeups/anonamename-6th-place-solution-birdnet-embedding-c) |
| 7 | MSU+YSDA+HSE | 0.75347 | 9 (0.83442) | [top 7th: sumix augmentation did all the work](https://www.kaggle.com/competitions/birdclef-2023/writeups/msu-ysda-hse-top-7th-solution-sumix-augmentation-d) |
| 8 | furu-nag | 0.75285 | 7 (0.83735) | [8th place: Multimodal Data Augmentation](https://www.kaggle.com/competitions/birdclef-2023/writeups/furu-nag-8th-place-solution-implementing-multimoda) |
| 9 | Synergy | 0.75201 | 8 (0.83474) | [9th place: 7 CNN Models Ensemble](https://www.kaggle.com/competitions/birdclef-2023/writeups/synergy-9th-place-solution-7-cnn-models-ensemble) |
| 10 | LeonShangguan | 0.74962 | 14 (0.83181) | [10th place solution](https://www.kaggle.com/competitions/birdclef-2023/writeups/leonshangguan-10th-place-solution) |

Shake-up (computed from public rank):
- Small shake-up at the top: public 1st (adsr) fell to 3rd; public 2nd and 3rd each rose one place to 1st and 2nd; ranks 4 and 5 unchanged. The overview paper: "the top public entry dropped to third, and otherwise the top five maintained their order on the private leaderboard."
- Biggest risers into the top 10: LeonShangguan public 14 to private 10 (+4); anonamename public 10 to private 6 (+4); MSU+YSDA+HSE public 9 to private 7 (+2).
- The only public top-10 team to drop out: Aphysict, public 6 (0.83767) to private 12 (0.74673), down 6. Outside the top 10, Natalia Yurasova rose public 20 to private 14 (+6).

### All published writeups (19 writeups found: 17 on Kaggle, 2 CEUR-only working notes)

| Private rank | Team | Title / URL | One-line key idea |
| --- | --- | --- | --- |
| 1 | Volodymyr | [Correct Data is All You Need](https://www.kaggle.com/competitions/birdclef-2023/writeups/volodymyr-1st-place-solution-correct-data-is-all-y) | Bypass the 500-per-species xeno-canto API cap to pull far more data; 3 SED models (eca_nfnet_l0, ConvNeXt-S, ConvNeXtV2-T) in ONNX with class-sampling weights |
| 2 | griffith (Lihang Hong) | [SED + CNN with 7 models ensemble](https://www.kaggle.com/competitions/birdclef-2023/writeups/griffith-2nd-place-solution-sed-cnn-with-7-models-); CEUR [paper-172](https://ceur-ws.org/Vol-3497/paper-172.pdf) | 3 SED + 4 CNN (2021-2nd-place style) models made to fit in 2 h CPU via OpenVINO (~40% faster) |
| 3 | adsr (Mario Lasseck) | [SED with attention on Mel frequency bands](https://www.kaggle.com/competitions/birdclef-2023/writeups/adsr-3rd-place-solution-sed-with-attention-on-mel-); CEUR [paper-175](https://ceur-ws.org/Vol-3497/paper-175.pdf) | SED head attending over frequency bands (rotate mel 90 degrees), reverb augmentation for domain shift, TorchScript + precomputed mels + inference timer |
| 4 | atfujita | [Knowledge Distillation Is All You Need](https://www.kaggle.com/competitions/birdclef-2023/writeups/atfujita-4th-place-solution-knowledge-distillation) | Distil Google's Bird Vocalization Classifier (too slow for 2 h) into 4 eca_nfnet_l0 CNNs; KD alone +0.0147 public / +0.0197 private |
| 5 | Yevhenii Maslov | [5th place solution](https://www.kaggle.com/competitions/birdclef-2023/writeups/yevhenii-maslov-5th-place-solution) | 15 SED EfficientNet fold models pretrained on 2021/2022, finetuned with pseudo labels, ONNX + ThreadPoolExecutor |
| 6 | anonamename | [BirdNET embedding + CNN](https://www.kaggle.com/competitions/birdclef-2023/writeups/anonamename-6th-place-solution-birdnet-embedding-c) | Concatenate frozen BirdNET V2.2 embeddings to a 2021-2nd-place CNN; 2-model ONNX ensemble |
| 7 | MSU+YSDA+HSE | [`sumix` augmentation did all the work](https://www.kaggle.com/competitions/birdclef-2023/writeups/msu-ysda-hse-top-7th-solution-sumix-augmentation-d) | `sumix` waveform-sum augmentation with loudness-scaled labels, self-distillation, 19 rexnet150/effnet-b2 models via OpenVINO |
| 8 | furu-nag | [Implementing Multimodal Data Augmentation Methods](https://www.kaggle.com/competitions/birdclef-2023/writeups/furu-nag-8th-place-solution-implementing-multimoda) | YOLOv8 "sound object detection" to pick crops, geographic and collaborative-filtering mixup, long-to-short time curriculum; single eca_nfnet_l0 family |
| 9 | Synergy | [7 CNN Models Ensemble](https://www.kaggle.com/competitions/birdclef-2023/writeups/synergy-9th-place-solution-7-cnn-models-ensemble) | 4 training rounds (labels, distillation, AWP/SWA, pseudo labels), 7 CNNs via OpenVINO with batched 8-file loading |
| 10 | LeonShangguan | [10th place solution](https://www.kaggle.com/competitions/birdclef-2023/writeups/leonshangguan-10th-place-solution) | "Progressive pretraining" across mel parameter sets, 6/7 small SED backbones, ONNX + ThreadPoolExecutor |
| 12 | Aphysict | [8 CNN models ensemble with OpenVINO](https://www.kaggle.com/competitions/birdclef-2023/discussion/412768) | 4 backbones x 2 spectrogram configs of the 2021-2nd-place CNN, OpenVINO, FilterAugment |
| 14 | Natalia Yurasova | [14-th place solution](https://www.kaggle.com/competitions/birdclef-2023/discussion/413209) | Small 144x244 input per 5 s chunk to fit up to 6 models incl. SED; ROI detection with `librosa.effects.split` |
| 18 | Overfitted! (tjamali) | [SED with attention](https://www.kaggle.com/competitions/birdclef-2023/writeups/18th-place-solution-sed-with-attention) | SED with attention on composite mixed mel-spectrograms (posted 2025-08-04) |
| 20 | yokuyama&moritake04&nyamoke | [SED + CNN ensemble using onnx](https://www.kaggle.com/competitions/birdclef-2023/writeups/yokuyama-moritake04-nyamoke-20th-place-solution-se) | 5-model SED + simple CNN ensemble (eca_nfnet_l0, effnet b0s, mobilenetv3) via ONNX |
| 24 | hyeongchan kim | [pre-training & single model](https://www.kaggle.com/competitions/birdclef-2023/writeups/hyeongchan-kim-24th-place-solution-pre-training-si) | Pretrain on 2020 to 2022 + xeno-canto, finetune effnet-b0, 5-fold ONNX; ~7 days of work |
| 37 | Kirderf | [TF CNN + BirdNet emb. cls. & XGB](https://www.kaggle.com/competitions/birdclef-2023/writeups/kirderf-37th-place-solution-tf-cnn-birdnet-emb-cls) | 12 models in 2 h: 5 TF CNNs (ONNX) + BirdNET TFLite + head and XGB on BirdNET embeddings |
| 592 | DS@GT (Miyaguchi, Zhong, Gustineli, Hayduk) | CEUR [paper-177](https://ceur-ws.org/Vol-3497/paper-177.pdf) "Transfer Learning with Semi-Supervised Dataset Annotation for Birdcall Classification" | Best working note award; Bird-MixIT source separation + BirdNET embeddings labelled semi-automatically, then XGBoost/logistic regression (best 0.79068 public / 0.68181 private; public rank 579) |
| 763 | Paul Nussbaum, PhD | [763rd Place Solution](https://www.kaggle.com/competitions/birdclef-2023/writeups/paul-nussbaum-phd-763rd-place-solution-for-the-bir); CEUR [paper-178](https://ceur-ws.org/Vol-3497/paper-178.pdf) | "Reading the Robot Mind": pseudo-inverse reconstruction of inputs from each layer, presented as audio/spectrograms for domain experts |
| 772 | Mihai Minut | CEUR [paper-176](https://ceur-ws.org/Vol-3497/paper-176.pdf) "Classic Approaches to Bird Song Classification" (Minut, Simionescu, Iftene) | 2-D/1-D CNNs from scratch vs EfficientNetV2B0 transfer learning, offline mixup dataset; best was a 1-D CNN with uniform background noise (private 0.63115) |

Host topics (not counted above): [Top Solutions Post](https://www.kaggle.com/competitions/birdclef-2023/discussion/412712) and [BirdCLEF Working Notes. Announcing winners!](https://www.kaggle.com/competitions/birdclef-2023/discussion/392897), summarised below. Ranks for DS@GT and Mihai Minut are from the API leaderboard by team name.

### Decision logs, ranks 1 to 3

#### 1st: Volodymyr (vladimirsydor)
Writeup: https://www.kaggle.com/competitions/birdclef-2023/writeups/volodymyr-1st-place-solution-correct-data-is-all-y (discussion 412808). Inference: https://www.kaggle.com/code/vladimirsydor/bird-clef-2023-inference-v1/notebook. GitHub: https://github.com/VSydorskyy/BirdCLEF_2023_1st_place. Paper: "TBD" in the writeup; no working note by this team appears in CEUR Vol-3497.

Summary: a data-first solution from 294 experiments ("half of them with 5 folds and half of them with full data training"). The key finding was that the training set's hard cap of 500 files per species is a xeno-canto API download bug, so re-downloading with a fixed API plus 2020 to 2022 competition data and 2020 extra data "can hugely enrich our training dataset". Training is two-stage (pretrain on 822 species with more than 10 samples, then tune on the 264 scored species), 5-second chunks, focal loss, 50 epochs, Adam, cosine LR, batch 64, and class-sampling weights `count ** -0.5` marked "SUPER IMPORTANT". The final submission is 3 SED models (eca_nfnet_l0, convnext_small_fb_in22k_ft_in1k_384, convnextv2_tiny_fcmae_ft_in22k_in1k_384) exported to ONNX. Scores: best CV 0.9083, public 0.84444, private 0.76392.

| # | Observation | Hypothesis | Experiment | Evidence | Decision | Quote |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `value_counts()` maxes at exactly 500 for many species | xeno-canto API bug: only the first 500-file JSON page per species is downloaded | Use fixed API; add 2023/2022/2021/2020 comp data + 2020 extra + XC, filtered to 2023 primary labels | not stated (no number) | Add the extra data in the final training stage | "using the fixed API can hugely enrich our training dataset" |
| 2 | Pretraining on 2020 to 2022 data helped with 2023-only data but stopped helping on LB after extra data was added (still helped CV) | Dirty pretraining data (duplicates) was the problem | Revisited in last week: dedup by author + primary_label, keep species with more than 10 samples (822 species), add XC files | "one position up in the public leaderboard and two positions up in the private leaderboard" | Keep 2-stage training for eca_nfnet_l0 and ConvNeXt-S | "don't forget to revisit even rejected hypotheses" |
| 3 | cmAP is threshold-free, unlike past F1 years | Standard CV on train clips will track LB | Stratified 5-fold, max prob per 5 s clip across whole sample; average folds rather than OOF | CV 0.9083 vs public 0.84444 / private 0.76392; "the rank correlation was pretty good" | Validate on CV, submit 2 to 3 folds, then retrain on full data for the ensemble | "it is pretty important to take mean across folds, NOT to do Out Of Fold" |
| 4 | Strong class imbalance (500 vs 1 sample) | Inverse-sqrt frequency sampling helps rare classes | `sample_weights = (counts / counts.sum()) ** (-0.5)` | not stated (no number) | Used in all stages | "SUPER IMPORTANT: Class sampling weights" |
| 5 | 2 h CPU limit blocks big ensembles | Export/quantize to speed up | ONNX; quantization for over a week; OpenVINO not tried | ONNX "improved the inference time slightly"; quantization "no success" | ONNX, 3-model SED ensemble | "Because of computational constraints, we couldn't use the golden rule of Deep Learning: Stack More Layers!" |
| 6 | Need background diversity | Zenodo no-call regions are realistic noise | Zenodo no-call as background vs 2021 2nd-place noise and ESC50 | ESC50 and 2021 noise listed under "did not work"; no numbers | Zenodo no-call background only | not stated |
| 7 | Small inference tweaks | Better aggregation of fold/time outputs | `pred = (pred**2).mean(axis=0) ** 0.5`; 0.75 x attention SED prob + 0.25 x max timewise prob | "marginal improvements" | Kept | "it is was a matter of first 3 places" |

Did not work (stated): massive pretraining on all XC; high-quality-only (>= 32 kHz) filter; longer training chunks; colored noise; CQT, LEAF; specialised finetuning (frozen backbone, lower LR); dual loss on attention and max probs; deep supervision; mixup alpha changes; transformer models such as ECAPA-TDNN; the 2021 2nd-place model.

#### 2nd: griffith (honglihang, Lihang Hong)
Writeup: https://www.kaggle.com/competitions/birdclef-2023/writeups/griffith-2nd-place-solution-sed-cnn-with-7-models- (discussion 412707). Inference notebooks: https://www.kaggle.com/code/honglihang/openvino-is-all-you-need and https://www.kaggle.com/code/honglihang/2nd-place-solution-inference-kernel. GitHub: https://github.com/LIHANG-HONG/birdclef2023-2nd-place-solution. Working note: L. Hong, "Acoustic Bird Species Recognition at BirdCLEF 2023: Training Strategies for Convolutional Neural Network and Inference Acceleration using OpenVINO", https://ceur-ws.org/Vol-3497/paper-172.pdf (fetched and read).

Summary: a 7-model ensemble (3 SED on 10 s clips: tf_efficientnetv2_s_in21k, seresnext26t_32x4d, tf_efficientnet_b3_ns; 4 CNNs from the 2021 2nd-place design: tf_efficientnetv2_s_in21k, resnet34d, tf_efficientnet_b3_ns on 15 s, tf_efficientnet_b0_ns on 20 s) made to fit the CPU limit by converting to OpenVINO. Data: 2020 to 2023 competition data, 2020 extra data, xeno-canto including recordings with 2023 species only in background (under 60 s). Two-stage training: pretrain on 834 species, finetune on 264, first with CrossEntropy then BCEWithLogits (sum). Heavy augmentation incl. OR-mixup on waves, spectrogram mixup, and "self mixup" summing six 10 s pieces of background-only recordings.

| # | Observation | Hypothesis | Experiment | Evidence | Decision | Quote |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Past BirdCLEF solutions are highly reusable | Gathering past top-team tricks transfers | Rebuilt SED + 2021-2nd-place CNN pipelines | not stated | Two model families in the ensemble | "I spent a lot of time gathering the solution shared by the top teams in the past competitions" |
| 2 | eBird recordings could add data | Allowed as external data | Asked host | Host confirmed eBird data is not public | Excluded eBird; used XC only | "I realized that ebird data is not public and cannot be used" |
| 3 | Pseudo labels may include missed no-calls | Hand-labelling potential no-calls would clean labels | SED pseudo labels, quantile threshold, ~1,800 records hand labelled by listening | "did not see improvement" | Not pursued further | "Maybe the pseudo label contains more FP rather than FN" |
| 4 | Loss choice affects convergence | CE converges faster, BCE scores better | CE first then BCEWithLogits(sum) in both stages | not stated (no number) | CE then BCE; some models CE only for diversity | "BCEWithLogitsLoss gives better score" |
| 5 | 2 h CPU limit | OpenVINO speeds CPU inference | Convert PyTorch to OpenVINO | "significantly reduce inference time(about 40%)"; eca_nfnet_l0 could not convert (timm stdconv uses train-mode batch_norm) | 7-model ensemble in OpenVINO | "That is the magic of ensembling 7 models." |
| 6 | Unsure how to combine logits | Rank averaging is principled; raw logit averaging is biased but may help | Weighted average of raw logits vs weighted rank average (ranks starting at 0 because of the 5 padded rows of 1) | Logit avg: 0.84 public / 0.76 private; rank avg: 0.83 public / 0.75 private | Chose raw-logit weighted average | "I choose it for final submission to have a gamble" |
| 7 | CV (first 60 s sliced, max over pieces) not correlated with LB | Changes that do not hurt CV are safe | Monitored CV while tuning on LB | not stated | Used CV as guardrail only | "CV does not show correlation with LB" |

Did not work: contrast augmentation, EMA, BirdNET, adjusting logits with neighbouring 5 s clips, Q-transform.

#### 3rd: adsr (Mario Lasseck)
Writeup: https://www.kaggle.com/competitions/birdclef-2023/writeups/adsr-3rd-place-solution-sed-with-attention-on-mel- (discussion 414102). Inference: https://www.kaggle.com/mariotsaberlin/bc23-3rd-place-solution-refactored. XC metadata dataset: https://www.kaggle.com/datasets/mariotsaberlin/xeno-canto-extended-metadata-for-birdclef2023. Working note (best working note award): M. Lasseck, "Bird Species Recognition using Convolutional Neural Networks with Attention on Frequency Bands", https://ceur-ws.org/Vol-3497/paper-175.pdf (fetched and read).

Summary: single-stage training on 659 classes (all 2021 + 2023 species + nocall) with background species at target 0.3; predictions filtered to the 264 2023 species. Input: log mel of 5 s chunks (n_fft 2048, hop 512, 128 mels, fmin 40, fmax 15000, power 2, top_db 100), scaled 0 to 255 as 3-channel image. Backbones: tf_efficientnet_b0_ns and tf_efficientnetv2_s_in21k. The SED head attends over frequency bands rather than time. Large augmentation set including reverb from impulse responses, chunk selection weighted by RMS energy or pseudo-label probability, and hard/soft pseudo labels for up to 8 species per chunk. Final private 0.76309 from public 0.84735 (public 1st).

| # | Observation | Hypothesis | Experiment | Evidence | Decision | Quote |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Species in soundscapes often occupy different frequency bands | Attention over frequency bands separates simultaneous callers with different pitch | Rotate the mel spectrogram 90 degrees before a standard SED network | not stated (no ablation number) | Core architecture | "it can help to distinguish species vocalizing at the same time but with different pitch" |
| 2 | Soundscape birds are distant: weaker, more reverb, attenuated highs vs clean XC focal recordings | Domain shift can be simulated | Convolve with Valhalla Vintage Verb impulse responses, 20% chance, dry/wet 0.2 to 1.0 | not stated | Kept | "To account for this difference between training and test data (domain shift), I added reverb" |
| 3 | CPU speed varies across Kaggle machines; timeouts | A timer plus masking avoids failures; shared inputs remove repeated work | Stop at ~118 min and mask unfinished parts; later precompute mels in RAM and use TorchScript with identical inputs across models | Early: only 3 models safely; after: "at least 7 models" (e.g. 4x B0 + 3x V2s) without timer | Prioritise speed over input diversity | "I prioritized inference speed over model diversity" |
| 4 | Many backbones tried | Accuracy vs speed trade-off favours small nets | resnet50/152, effnet b2 to b4, efficientformer_l3, v2_m, densenet121, eca_nfnet_l0 | Best single EffNetV2s 0.83386 public / 0.74104 private; ResNet50 0.83288 public / 0.7482 private (best private single, unused); best private ensemble 0.76365 (8 models: 5x B0 + 3x V2s, mean) | Keep B0 + V2s only | not stated |
| 5 | Pretrain-then-finetune is common | not stated | Finetuning using only 2023 species data | Listed under things that did not work well enough | Train once on 659 classes | "I didn't use pretraining followed by finetuning" |
| 6 | ONNX/OpenVINO popular for speed | They would speed his pipeline | Converted models | "speed up was only achieved for small batch sizes" | Stayed with TorchScript | not stated |

Did not work: model soup, MultiLabelSoftMarginLoss, knowledge distillation, any postprocessing (neighbour-window or file-level boosting).

### Ranks 4 to 10 scorecards

| Rank / team | Backbone(s) | Front end | Head / pooling | Augmentation | Pseudo-labels | Distillation | Export | Ensemble vs time | Did not work |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 atfujita | eca_nfnet_l0 x4 (2021 2nd-place CNN design) | 32 kHz; variants: 128 mels, fmin 20, fmax 16000, win 2048, hop 512, top_db 80; same with balanced sampling; PCEN; 64 mels, fmin 50, fmax 14000, win 1024, hop 320. 20 s random training clips | CNN (2021 2nd place) | Gain/GainTransition, Gaussian noise/SNR, ESC50 rain+frog short noises, Zenodo background (60 min fewest calls per set), LowPass, PitchShift, mixup p=1.0 | not stated | Yes: 0.1 x BCE + 0.9 x KLDiv from precomputed Google Bird Vocalization Classifier predictions, T=20, up to 400 epochs; ablation 0.80603/0.70782 base to 0.82073/0.72752 with KD (public/private) | PyTorch JIT | 4 models, "total 110min", simple average; 0.84019 public / 0.75688 private | focal loss, other backbones, adan/lion/ranger21/shampoo, CMO, CQT, stride (1,1), KD from scratch |
| 5 Yevhenii Maslov | tf_efficientnet_b1_ns, b2_ns, b3_ns, tf_efficientnetv2_s_in21k | 5 s clips; mel params not stated | SED (2021 4th-place tattaka design) | Waveform mixup p=1, OneOf(white/pink/brown noise, noise injection, ESC50, no-call) p=0.5; 2 time masks + 1 freq mask | Some models finetuned on soft/hard pseudo labels; best single uses hard PL on XC data (0.81836 public / 0.72714 private, 10 min) | not stated | ONNX + ThreadPoolExecutor | 15 fold models averaged | not stated |
| 6 anonamename | eca_nfnet_l1, seresnext26t_32x4d + frozen BirdNET V2.2 embeddings | 32 kHz, win 1024, hop 320, fmin 0, fmax 14000, 128 mels; 30 s training input, 5 s inference (BirdNET gets first 3 s) | CNN (2021 2nd place) output concatenated with BirdNET embedding | Shift, mixup, Gaussian noise, random lowpass, random power, freq/time masking; oversampling incl. reverb copies of minority classes | not stated | none | ONNX + ThreadPoolExecutor | 2 models averaged; history 0.80/0.71 to 0.82/0.74 (BirdNET emb + aug) to 0.83/0.75 | background noise, BirdCLEF 2022 2nd-place postprocess, OpenVINO (no faster than ONNX), MFCC, CQT, taxonomy features |
| 7 MSU+YSDA+HSE | rexnet150 (timm), efficientnet_b2 (torchvision), plus attention-head ("time") variants | 5 s random training crop, first 5 s at validation; mel params not stated | CNN and multi-head self-attention classifier head | `sumix` p=1, concatmix p=0.5, mel mixup Beta(1.5,1.5) p=1, cutmix p=0.5 | none stated | Self-distillation: loss 0.33 BCE + 0.34 KL(s,t) + 0.33 KL(t,s); 200 epochs, EMA 0.999 | OpenVINO | 19 models; 5 rexnet150 alone 0.83194 public / 0.7471 private | pretraining on 2021/2022, any background or Gaussian/colored noise, LR schedulers, focal losses, weighted samplers, SpecAugment, SwinV2/ConvNeXt |
| 8 furu-nag | eca_nfnet_l0 (2021 2nd-place CNN design), nmel 128 and nmel 64 variants | mel 128 / 64 (other params not stated); time-segment curriculum 15 to 1 segments per epoch | CNN | YOLOv8 sound-object-detection crop selection and box-based frequency masking, geographic mixup, "resonance" (collaborative-filtering) mixup, inner mixup per geo cluster | not stated | not stated | not stated | 6 single models; best single 0.82628/0.73777; ensemble 0.83616 public / 0.75285 private | not stated |
| 9 Synergy | efficientnet_b0, eca_nfnet_l0, convnext_tiny | 5 s clips, hop 320, 64 mels (64x501; B0 upscaled to 128x1002) | CNN + attention head (rounds 3 to 4) | HFlip, cutout, pixel dropout, pink/Gaussian noise, noise injection, random volume; AWP, SWA | Round 4: pseudo labels as new secondary labels at 0.5 ("improved our score a lot") | Round 2 distillation (CV ~.79) | OpenVINO; 8 audios per loader for ~20% speedup | 7 models (2 B0 + 2 nfnet + 3 convnext); 60+ timeouts | SED models, Q-transform, >5 s training, rolling mean; BirdNET blend and x1.5 postprocess were better on private but not selected |
| 10 LeonShangguan | efficientnetv2_m, eca_nfnet_l0, efficientnet b0 (written "efficientnet_v0"), mnasnet_100, spnasnet_100, mobilenetv2_100 (seresnext50, resnet34 dropped) | 5 s clips; finetuned at n_mels 128, n_fft 1024, hop 320 | SED (BirdCLEF 2022 kaerunantoka notebook) | Gaussian, background, pink noise, gain, cutmix, mixup ("very helpful") | not stated | none | ONNX (with quantization) + ThreadPoolExecutor | 6/7 models, 1 to 2 folds each; 70+ timeouts | not stated |

### Organizer recap, CLEF working notes, and external sources

- **Top Solutions Post** (discussion 412712, user snnclsr, 2023-05-25; a community index rather than a host post): links writeups for places 1, 2, 4, 5, 6, 7, 8, 9, 10, 12, 20, 24, 37; the 3rd-place post (414102) was published later (2023-05-31) and is not in the list.
- **BirdCLEF Working Notes. Announcing winners!** (discussion 392897, host stefankahl, 2023-03-07, updated July 12): invites 4 to 8 page working notes to CEUR-WS via EasyChair (track LifeCLEF, Task 1 BirdCLEF); deadlines: working notes June 7, review June 8 to 22, acceptance June 23, camera-ready July 7, award announcement July 12, 2023. Two USD 2,500 awards, judged by three hosts and one external reviewer, went to **DS@GT** (Anthony Miyaguchi, Nathan Zhang [sic in post; paper-177 says Zhong], Murilo Gustineli, Chris Hayduk), "Transfer Learning with Semi-Supervised Dataset Annotation for Birdcall Classification", and **Mario Lasseck (adsr)**, "Bird Species Recognition using Convolutional Neural Networks with Attention on Frequency Bands".
- **Overview paper** (fetched and read in full): "Overview of BirdCLEF 2023: Automated Bird Species Identification in Eastern Africa", Stefan Kahl, Tom Denton, Holger Klinck, Hendrik Reers, Francis Cherutich, Hervé Glotin, Hervé Goëau, Willem-Pier Vellinga, Robert Planqué, Alexis Joly. CEUR-WS Vol-3497, https://ceur-ws.org/Vol-3497/paper-164.pdf. Key content:
  - Two changes vs prior years: padded cmAP (p = 5 "free" examples per class, to limit noise from rare species) replacing F1 variants, and a 2-hour CPU limit "to ensure that the developed models can run efficiently on modest compute resources"; a side effect is "reducing the impact of ensembling".
  - Baseline: "BirdNET 2.2 with no modifications gave a score of 0.771 on the public board and 0.664 on the private leaderboard." Winner: 0.844 public / 0.764 private.
  - Themes: top competitors re-downloaded XC beyond the 500-per-species cap; the 2nd-place competitor found inconsistencies mapping XC scientific names to eBird codes; ONNX "was particularly popular", OpenVINO gave large gains for some; Lasseck's timer and his observation that OpenVINO only beats ONNX at small batch sizes (paper attributes this to SIMD over the batch dimension); Zenodo past test sets mostly used for no-call segments; most top teams pretrained then finetuned, mostly restricting pretraining "to the 250 species appearing in previous competitions".
  - Five working notes accepted: Miyaguchi et al. (source separation for pseudo labels, UMAP), Lasseck, Hong (OpenVINO 7-model ensemble), Nussbaum (pseudo-inverse reconstruction), Minut et al. (ImageNet weights beat custom CNNs).
  - Non-paper excerpts: 4th place atfujita distilled the Google Bird Vocalizations model following "Knowledge distillation: A good teacher is patient and consistent"; 1st place Volodymyr balanced class sampling and, per the paper, trained on 30-second segments with attention pooling so a 30 s-trained model applies to 5 s windows (conflicts with the writeup's "5 second chunk"; see UNVERIFIED).
  - Conclusion: "three approaches that we might call strong on Kaggle fundamentals, one entry which leveraged OpenVino to get a particularly large solution, and one entry which used model distillation".
- **Team working notes in CEUR Vol-3497** (from the volume index, https://ceur-ws.org/Vol-3497/): paper-172 Hong (2nd), paper-175 Lasseck (3rd), paper-176 Minut, Simionescu, Iftene (private 772), paper-177 Miyaguchi, Zhong, Gustineli, Hayduk, DS@GT (private 592), paper-178 Nussbaum (private 763). Papers 172, 175, 176, 177 fetched and read; their numbers are in the technique blocks. No working note from places 1 or 4 to 10.
- **Overview vs primary-source conflicts**: the overview says Lasseck benefited from "applying SED attention over time", but paper-175 Table 3 shows frequency attention (M6 74.246 private) beating the original time-attention head (M7 74.002); trust paper-175. The overview and host post spell the DS@GT author "Nathan Zhang"; paper-177 itself says "Nathan Zhong" (nathanzhong@gatech.edu). Hong's paper reports the OpenVINO speedup as "about 45%" vs "about 40%" in the writeup, and the ensemble at 0.84123 public vs the leaderboard's 0.84292.
- **GitHub repos linked from top-10 writeups**: 1st https://github.com/VSydorskyy/BirdCLEF_2023_1st_place; 2nd https://github.com/LIHANG-HONG/birdclef2023-2nd-place-solution; 4th https://github.com/AtsunoriFujita/BirdCLEF-2023-Identify-bird-calls-in-soundscapes; 5th https://github.com/yevmaslov/birdclef-2023-5th-place-solution; 8th https://github.com/furu-kaggle/birdclef2023. (URLs taken from writeups; not fetched.)

### Per-writeup technique blocks (all 19 writeups)

Sources per block: the Kaggle writeup unless marked; CEUR working notes paper-172, 175, 176, 177 were fetched and read (paper-178 was not). Numbers are quoted exactly as written.

#### 1st: Volodymyr (writeup 412808)
- Front end: 5 s training chunks ("5 second chunk"); sample rate, n_fft, hop, n_mels, fmin/fmax not stated; CQT and LEAF tried and dropped. (Overview paper claims 30 s training segments; see UNVERIFIED.)
- Model / weights: SED with eca_nfnet_l0, convnext_small_fb_in22k_ft_in1k_384, convnextv2_tiny_fcmae_ft_in22k_in1k_384 (ImageNet-21k/1k timm weights by name); start LR 1e-3 for nfnet, 1e-4 for ConvNeXts.
- Head / pooling: attention SED; output = 0.75 x attention SED probs + 0.25 x max timewise probs.
- Labels: not stated beyond primary labels; species with one sample split into 2 so every species is in train and val; duplicates removed (same duration, author, primary_label; later also author + primary_label).
- Loss: focal loss.
- Augmentations: OR-mixup p=0.5; background noise from Zenodo no-call regions; RandomFiltering (custom random equaliser); SpecAug freq (max length 10, max lines 3, p=0.3) and time (max length 20, max lines 3, p=0.3).
- Schedule: 50 epochs, Adam, CosineAnnealing from 1e-4 (or 1e-3) to 1e-6, batch 64; class sampling weights `(count/total) ** -0.5`; stratified 5-fold for validation, then full-data retrain per setup; pretrain on 822 species (more than 10 samples) then tune on 264; "Same setups for pretrain and finetune".
- Pseudo-labelling / distillation: none stated.
- Inference: ONNX ("improved the inference time slightly"); quantization failed; ensemble of 3 SED models; fold/ensemble mean as `(pred**2).mean(axis=0) ** 0.5`; runtime not stated.
- Reported effect: pretraining revisit "one position up in the public leaderboard and two positions up in the private leaderboard"; final CV 0.9083368282233681, public 0.84444, private 0.76392; inference tricks "marginal improvements". See decision log.
- Did not work: pretrain on all XC; 2021 2nd-place background noise; ESC50 background; only >= 32 kHz samples; 2021 2nd-place model; larger chunks; colored noise; CQT, LEAF; special finetuning (smaller LR, fewer epochs, frozen backbone, split LRs); loss on attention + max probs; deep supervision; other mixup alpha; transformers (e.g. ECAPA-TDNN).

#### 2nd: griffith / Lihang Hong (writeup 412707; CEUR paper-172)
- Front end (paper Table 1): SED V2-s 128 mels, 0 to 16000 Hz, window 2048, hop 417; SED b3-ns 128, 50 to 14000 Hz, 1024, hop 535; SED seresnext26t 128, 0 to 16000, 2048, hop 627; CNN V2-s 64 mels, 50 to 14000, 1024, hop 320; CNN b3-ns 128, 50 to 14000, 1024, hop 535; CNN b0-ns and resnet34d 128, 0 to 16000, 2048, hop 627. Clips: SED 10 s; CNN 15 s (b0 20 s); paper: CNN trained on "15 to 20 seconds audio clips"; 3 models' heads finetuned on 30 s clips. Q-transform tried, dropped.
- Model / weights: SED (tf_efficientnetv2_s_in21k, seresnext26t_32x4d, tf_efficientnet_b3_ns) + 2021-2nd-place CNN (tf_efficientnetv2_s_in21k, resnet34d, tf_efficientnet_b3_ns, tf_efficientnet_b0_ns); timm pretrained.
- Head / pooling: SED fed 10 s but head applied to centered 5 s of the CNN feature map, then max over framewise; CNN per 2021 2nd place.
- Labels: dataloader weights from primary and secondary labels (writeup); paper: WeightedRandomSampler to a uniform species distribution; background-only XC recordings (under 60 s) included.
- Loss: CrossEntropyLoss first, then BCEWithLogitsLoss(reduction='sum'); some models CE only (paper Table 2: seresnext SED and b0 CNN CE only).
- Augmentations: GaussianNoise, PinkNoise, Gain, NoiseInjection, background noise (2020/2021 nocall, rainforest, environment sounds, freefield1010, warblrb, birdvox nocall), PitchShift, TimeShift, FrequencyMasking, TimeMasking, OR-mixup on waveforms, mixup on spectrograms, upper-frequency lowering p=0.5, self-mixup (60 s split to 6 x 10 s and summed).
- Schedule: 2 stages, pretrain 834 species then finetune 264; trained on Colab A100 (paper); validation ~4000 audios, padded cmAP on first 60 s (paper); epochs, LR, optimizer not stated.
- Pseudo-labelling: SED pseudo labels to find potential no-calls, ~1,800 records hand labelled, no gain. Distillation: none.
- Inference: PyTorch to ONNX to OpenVINO; 7-model weighted average of raw logits; SED TTA (2 s); runtime cut "about 40%" (writeup) / "about 45%" (paper).
- Reported effect (paper Table 3, CV / public / private): SED V2-s baseline 0.86547 / 0.81257 / 0.71667; + additional audios 0.86741 / 0.81725 / 0.72584; + more background noise 0.86484 / 0.81935 / 0.73047; + OR Mixup 0.86053 / 0.82349 / 0.73141; + class-balanced sampling 0.85610 / 0.82209 / 0.73008; ensemble (4 + resnet34d CNN) public 0.82922 / private 0.73869 vs (5 + CNN) 0.83110 / 0.74318. Background noise helped SED but hurt CNN (CNN V2-s 0.82162/0.73684 vs 0.81823/0.73426). Final single models 0.71734 to 0.73985 private; paper ensemble 0.84123 public / 0.76369 private (Kaggle LB shows 0.84292 public for the team's selected submission). Logit average 0.84/0.76 vs rank average 0.83/0.75 (writeup).
- Did not work: contrast, EMA, BirdNET, neighbour-clip logit adjustment, Q-transform; hand labelling.

#### 3rd: adsr / Mario Lasseck (writeup 414102; CEUR paper-175)
- Front end: 32 kHz; log mel of 5 s chunks, n_fft 2048, hop 512, 128 mels, fmin 40, fmax 15000, power 2.0, top_db 100; scaled to 0 to 255, 3-channel image.
- Model / weights: tf_efficientnet_b0_ns, tf_efficientnetv2_s_in21k (ImageNet); ResNet50 tested (best private single 0.7482) but not used.
- Head / pooling: SED head with attention over frequency bands (mel rotated 90 degrees).
- Labels: 659 classes (2021 + 2023 species + nocall); background species soft target 0.3; hard/soft pseudo labels for up to 8 species per chunk; predictions reduced to 264.
- Loss: BCEWithLogitsLoss (paper).
- Augmentations: chunk at random position, unweighted / RMS-energy-weighted / pseudo-label-weighted; cyclic shift; random transfer-function filter; time-domain mixup with same species, random species, nocall; random gains; pitch shift and time stretch (local and global); Gaussian/pink/brown noise; short noise bursts; reverb (20% chance, dry/wet 0.2 to 1.0); varied resize interpolation; color jitter.
- Schedule: Adam, one-cycle CosineAnnealingLR from 0.001 (paper); 8 folds made, mostly 3 used; validation on first 5 s; epochs and batch not stated.
- Pseudo-labelling: yes (used for labels and chunk weighting); rounds not stated. Distillation: tried, dropped.
- Inference: TorchScript (frozen), mels precomputed in RAM and shared across models; timer stop at ~118 min with masking; unweighted mean; final at least 7 models (e.g. 4 x B0 + 3 x V2s); best private ensemble 0.76365 used 8 (5 x B0 + 3 x V2s).
- Reported effect (paper Table 3, private / public cmAP %): M1 baseline B0 unweighted 71.553 / 80.949; M2 chunk weighting 75% RMS, 25% pseudo label 71.786 / 81.289; M3 V2s 71.713 / 81.853; M4 weighting 45% RMS, 15% pseudo label 73.010 / 82.299; M5 B0 + extended 2023 XC 73.733 / 82.808; M6 + reverb 74.246 / 83.164; M7 time-attention SED instead 74.002 / 82.897; M8 ResNet50 74.820 / 83.288; M9 V2s 74.104 / 83.386.
- Did not work: model soup, MultiLabelSoftMarginLoss, knowledge distillation, finetuning on 2023 species only, ONNX/OpenVINO (speedup only at small batch), postprocessing, weighting models in the ensemble (paper).

#### 4th: atfujita (writeup 412753)
- Front end: 32 kHz; (1) 128 mels, fmin 20, fmax 16000, window 2048, hop 512, top_db 80, NormalizeMelSpec; (2) same + balanced sampling; (3) PCEN with same params; (4) 64 mels, fmin 50, fmax 14000, window 1024, hop 320; 20 s random training clips (short audio repeated).
- Model / weights: 4 x eca_nfnet_l0 (ImageNet), 2021-2nd-place CNN design.
- Head / pooling: 2021 2nd-place CNN head.
- Labels: primary_label only; no-call = all zeros.
- Loss: 0.1 x BCEWithLogitsLoss + 0.9 x KLDivLoss to Google Bird Vocalization Classifier predictions; softmax temperature 20 (tried 5, 10, 20, 30).
- Augmentations: OneOf(Gain, GainTransition); OneOf(AddGaussianNoise, AddGaussianSNR); AddShortNoises ESC50 rain/frog; AddBackgroundNoise Zenodo (60 min fewest calls per set, 30 s pieces, training) and aicrowd2020_noise_30sec + ff1010bird_nocall (pretraining); LowPassFilter; PitchShift; mixup p=1.0 (better than 0.5).
- Schedule: 5-fold StratifiedKFold, 4 folds used; up to 400 epochs (converge 100 to 300), early stopping 10 (pretrain) / 20 (train); AdamW lr 5e-4 pretrain, 2.5e-4 train, wd 1e-6; CosineLRScheduler(t_initial=10, warmup_t=1, cycle_limit=40, cycle_decay=1.0, lr_min=1e-7); pretrain on BirdCLEF 2021/2022; 1 x RTX 3090, 30 to 40 h pretraining, 9 to 12 h training per model.
- Pseudo-labelling: none. Distillation: teacher predictions precomputed from Kaggle Models bird-vocalization-classifier (teacher cmAP_5 0.9479 on his validation).
- Inference: PyTorch JIT, 4 models, simple average, "total 110min".
- Reported effect (public / private): base 0.80603 / 0.70782; + KD 0.82073 / 0.72752; + XC 0.82905 / 0.74038; + pretraining 0.8312 / 0.74424; + 4-model ensemble 0.84019 / 0.75688. Singles: 0.8312/0.74424, 0.83106/0.74406, 0.83005/0.74134 (PCEN), 0.83014/0.74201.
- Did not work: focal loss; splitting low-sample classes; non-nfnet backbones; adan/lion/ranger21/shampoo; CMO; CQT; first stride (1,1) (too slow); Zenodo pretraining; KD from scratch; combined mel/PCEN/CQT channels.

#### 5th: Yevhenii Maslov (writeup 412903)
- Front end: 5 s clips; mel params not stated.
- Model / weights: SED (2021 4th-place design) with tf_efficientnet_b1_ns, b2_ns, b3_ns, tf_efficientnetv2_s_in21k.
- Head / pooling: SED attention.
- Labels: primary and secondary labels; per-sample BCE weight from rating.
- Loss: BCEWithLogitsLoss, rating-weighted.
- Augmentations: pretrain white noise p=0.5 only; finetune waveform mixup p=1 + OneOf(white, pink, brown noise, noise injection, ESC50, no-call) p=0.5; 2 time masks p=0.5 each, 1 freq mask p=0.5.
- Schedule: pretrain 2022/2021 then finetune 2023; 4-fold stratified + a 5th full-data model; AdamW lr 5e-4, wd 1e-3; CosineLRScheduler default; 40 epochs.
- Pseudo-labelling: some models finetuned on soft/hard pseudo labels; best single used hard PL on XC data. Distillation: none.
- Inference: ONNX runtime + ThreadPoolExecutor; 15 fold models averaged (6 share first three backbone layers); best single "10 minutes submission time".
- Reported effect: full-fit model "consistently better than one-fold by 0.002-0.003 public and private LB"; best single 0.72714 private / 0.81836 public.
- Did not work: not stated.

#### 6th: anonamename (writeup 412708)
- Front end: 32 kHz, window 1024, hop 320, fmin 0, fmax 14000, 128 mels, power 2, top_db None; 30 s training input; inference 5 s to CNN, first 3 s to BirdNET.
- Model / weights: 2021-2nd-place CNN with eca_nfnet_l1 or seresnext26t_32x4d, concatenated with frozen BirdNET-Analyzer V2.2 embeddings (V2.2 slightly better CV than V2.3; padded to at least 1 s).
- Head / pooling: CNN output + averaged BirdNET 3 s embeddings over 30 s, then linear layers.
- Labels: primary 0.9995, secondary 0.4 or 0.5, label smoothing 0.01.
- Loss: BCEWithLogitsLoss.
- Augmentations: audiomentations Shift; mixup (2021 2nd place); Gaussian noise; random lowpass; random power; FrequencyMasking, TimeMasking; oversampling to at least 20 per class, doubled samples with 2+ secondary labels, reverb/echo copies of minority classes (effect "minimal").
- Schedule: pretrain BirdCLEF 2021 + 2022, then 2023; StratifiedKFold(5) on primary label, final on all data; AdamW wd 1e-4; warmup 0 to 3 epochs (3e-6 to 3e-4) then cosine 3 to 70 epochs (3e-4 to 3e-6).
- Pseudo-labelling / distillation: none.
- Inference: ONNX + ThreadPoolExecutor; 2 models averaged.
- Reported effect (private / public): 2021-2nd CNN with pretrain 0.71 / 0.80; + aug + BirdNET embedding 0.74 / 0.82; + oversampling + ensembling 0.75 / 0.83.
- Did not work: background noise; 2022 2nd-place postprocess; OpenVINO (no faster than ONNX); MFCC; CQT; taxonomy FAMILY features.

#### 7th: MSU+YSDA+HSE (writeup 412922)
- Front end: random 5 continuous seconds for training, first 5 s for validation; mel params not stated.
- Model / weights: rexnet150 (timm), efficientnet_b2 (torchvision), dropout 0.3, drop_path 0.2; "-time" variants with multi-head self-attention classifier (head_size 32, 24 heads, attention dropout 0.3).
- Head / pooling: CNN clip head, or attention classifier with learned per-class queries.
- Labels: primary + secondary labels.
- Loss: binary cross-entropy per class; distillation stage 0.33 BCE + 0.34 KL(student||teacher) + 0.33 KL(teacher||student).
- Augmentations: concatmix p=0.5; `sumix(min_percent=0.3, max_percent=1.0)` p=1; mel mixup Beta(1.5, 1.5) p=1; mel cutmix Beta(1.5, 1.5) p=0.5.
- Schedule: AdamW constant LR 1e-3, wd 1e-2 (none on norm layers); EMA 0.999; 200 epochs; batch 336; bfloat16; single A100 40 GB; final models on full data.
- Pseudo-labelling: none. Distillation: self-distillation from a same-architecture teacher (prefix `rkl`).
- Inference: OpenVINO (faster than ONNX on Kaggle CPUs); 19 models.
- Reported effect: 5 rexnet150 full-data KD 0.7471 private / 0.83194 public; 5 rexnet150-time 0.75151 / 0.83261; CV-best 20-model ensemble 0.75021 / 0.83328; final 0.75347 private.
- Did not work: pretraining on BirdCLEF 2021/2022; any background noise; LR schedulers; Gaussian/colored noise; timm tf_efficientnet_b2_ns; SwinV2/ConvNeXt; manifold mixup; focal/soft focal loss; weighted samplers; SpecAugment.

#### 8th: furu-nag (writeup 412871)
- Front end: nmel 128 and nmel 64 variants; other mel params not stated; time-segment curriculum from 15 segments to 1 across epochs (global to local).
- Model / weights: eca_nfnet_l0 (2021 2nd-place design).
- Head / pooling: 2021 2nd-place CNN head.
- Labels: secondary labels used in training; validation on primary-only data.
- Loss: not stated.
- Augmentations: YOLOv8 sound-object detection (trained on host-pointed Zenodo data) to choose offsets and drive frequency masking; geographic mixup (lat/lon to 2 decimals); "resonance" mixup by collaborative filtering; inner mixup in geo clusters.
- Schedule: pretrain BirdCLEF 2020 to 2022; single train/test split, validation on 30 s split into 5 s, bootstrapped to 8,400 samples; other params not stated.
- Pseudo-labelling / distillation: not stated.
- Inference: 6 models (3 nmel128 with 300-stride prediction + 3 nmel64); export not stated.
- Reported effect (public / private): best single 0.82628 / 0.73777; others 0.82475/0.73301, 0.82786/0.73341, 0.82279/0.72918, 0.82172/0.73223, 0.82149/0.72850; ensemble 0.83616 / 0.75285.
- Did not work: not stated.

#### 9th: Synergy (writeup 412794)
- Front end: 5 s clips; final hop 320, 64 mels, 64x501 (B0 bilinear-upscaled to 128x1002); round 1 hop 512, 64x313 upscaled to 128x636.
- Model / weights: efficientnet_b0, eca_nfnet_l0, convnext_tiny.
- Head / pooling: CNN, attention head in rounds 3 to 4.
- Labels: competition labels; round 4 pseudo labels as new secondary labels with hard probability 0.5; convnext finetuned toward secondary-label targets for diversity.
- Loss: not stated (softmax better than sigmoid until ~0.82 public, then sigmoid).
- Augmentations: HFlip, random cutout, pink and Gaussian noise, noise injection, random volume, pixel dropout; AWP, SWA.
- Schedule: round 1 labels on 2022 + 2023 (CV ~.79); round 2 distillation (CV ~.79); round 3 2021 to 2023 with AWP/SWA/attention (CV ~.8); round 4 pseudo labels on 2023 (CV ~.81, "mild leak"); CV = first 5 s of clips; epochs/LR not stated.
- Pseudo-labelling / distillation: both, as above.
- Inference: OpenVINO; 8 audios per DataLoader (+20% speed); 7 models (2 B0 + 2 nfnet + 3 convnext); sigmoid after weighted averaging; more than 60 timeouts.
- Reported effect: pseudo labelling "improved our score a lot" (no number).
- Did not work: SED models, Q-transform, more than 5 s training, rolling mean with neighbours; BirdNET blend and x1.5 boost above 0.96 were better on private but not selected.

#### 10th: LeonShangguan (writeup 412713)
- Front end: 5 s clips; final n_mels 128, n_fft 1024, hop 320 after "progressive pretraining" over many parameter sets.
- Model / weights: efficientnetv2_m, eca_nfnet_l0, efficientnet b0 (written "efficientnet_v0"), mnasnet_100, spnasnet_100, mobilenetv2_100; 3 models with 2022 pretrain weights.
- Head / pooling: SED (2022 kaerunantoka notebook).
- Labels: primary 1, secondary 0.3.
- Loss: BCEWithLogits + BCEFocal2WayLoss.
- Augmentations: GaussianNoise, background noise, PinkNoise, gain, cutmix, mixup ("very helpful").
- Schedule: 5-fold stratified, best 1 or 2 folds per model; 2023 data only (+2022 pretrain); epochs/LR not stated.
- Pseudo-labelling / distillation: none.
- Inference: ONNX (with quantization) + ThreadPoolExecutor; 6/7 models; more than 70 timeouts.
- Reported effect: not stated numerically.
- Did not work: seresnext50, resnet34 (weak CV).

#### 12th: Aphysict (discussion 412768)
- Front end: two spectrogram configurations per backbone (as in 2022 11th place); params not stated; torchaudio MelSpectrogram replaced by Convmelspec `Spectrogram` for ONNX export.
- Model / weights: 2021-2nd-place CNN with seresnext26t_32x4d, tf_efficientnetv2_s_in21k, tf_efficientnet_b3_ns, eca_nfnet_l0.
- Head / pooling: 2021 2nd-place CNN; fixed-size `avg_pool2d`.
- Labels / loss / schedule: not stated.
- Augmentations: AddBackgroundNoise (incl. no-call set made from 2022 test soundscapes), Gain, Shift; mixup, cutmix, FilterAugment, time and freq masks.
- Pseudo-labelling / distillation: none stated.
- Inference: PyTorch to ONNX to OpenVINO; single model ~15 min; OpenVINO ~50% faster on the submission machine; 8 models.
- Reported effect: best single 0.72463 private; FilterAugment better than LowPassFilter on public, worse on private; final 0.74673 private (public 6th).
- Did not work: not stated.

#### 14th: Natalia Yurasova (discussion 413209)
- Front end: mel f_min 100, f_max 15000; image (1, 144, 244) per 5 s; SED trained on 15 to 25 s clips; ROI via `librosa.effects.split()` (top_db chosen carefully).
- Model / weights: EfficientNetV2-S with geographic coordinates (converted to Cartesian) as extra input; SED with EfficientNetV2-S.
- Labels: primary only (secondary labels did not work).
- Loss: weighted sum of BCEWithLogitsLoss for species and bird families.
- Augmentations: mixup with other records and no-call, pink/Gaussian noise, random volume, fade in/out, random low/high pass.
- Schedule / pseudo-labels / distillation: not stated.
- Inference: up to 6 models averaged, no pre/post-processing; no ONNX/OpenVINO.
- Reported effect: not stated numerically.
- Did not work: secondary labels; EfficientNetB0; training on all data from 5 s with first-5 s validation; boosting repeated birds; boosting neighbouring chunks.

#### 18th: Overfitted! / tjamali (writeup 596605, posted 2025-08-04)
- Front end: 32 kHz mono, 5 s periods, n_mels 224; audio prepared to 30 s segments.
- Model / weights: tf_efficientnet_b0_ns (timm).
- Head / pooling: two parallel AttBlockV2 (clipwise + framewise, averaged); max + average pooling.
- Labels: primary ~0.995, background ~0.3, label smoothing; rare birds forced into training folds.
- Loss: BCEFocal2WayLoss.
- Augmentations: composite mel from up to 3 mixed clips; white/pink noise, volume, pitch shift, time stretch; random power, frequency shaping, CutMix, MixUp.
- Schedule: stratified 5-fold; AdamW, LR 1e-3, wd 1e-6; ReduceLROnPlateau factor 0.9, patience 5; batch 32; AMP.
- Pseudo-labelling / distillation: none. Inference: clipwise outputs; export, ensemble, runtime not stated.
- Reported effect / did not work: not stated. Code: https://github.com/tjamali/kaggle-birdclef-2023.

#### 20th: yokuyama&moritake04&nyamoke (writeup 412742)
- Front end: 32 kHz, 5 s, n_fft 2048, win 2048, hop 320, f_min 50, f_max 14000, 128 mels, top_db 80, ImageNet normalisation; pretraining on 15 s.
- Model / weights: eca_nfnet_l0 (SED and CNN), tf_efficientnetv2_b0 (SED), tf_efficientnet_b0.ns (CNN), tf_mobilenetv3_large_100 (CNN); drop_rate 0.5, drop_path 0.2.
- Labels: secondary 0.5; nocall data with all-zero labels; oversample to at least 50 per class.
- Loss: BCEWithLogitsLoss, label smoothing 0.0025.
- Augmentations: 50% random crop / 50% first 5 s; AddBackgroundNoise (2021 background set), AddGaussianSNR, AddGaussianNoise; freq/time masking (shape // 5); mixup and cutmix alpha 0.5.
- Schedule: AdamW lr 1e-3, wd 1e-2; OneCycleLR (pct_start 0.1, div_factor 1e3, max_lr 1e-3); 30 epochs; batch 32; StratifiedKFold(5); pretrain BirdCLEF 2021/2022.
- Inference: ONNX ("considerably faster than torchscript"); shared preprocessing cached in a dict; SED framewise and clipwise averaged; 5 models.
- Reported effect: not stated numerically.
- Did not work: pink noise, random volume, focal loss, long training durations on 2023, neighbour context (timeout), moving averages, large models, geometric mean, LSTM head, strong dropout, rank ensemble, hand labelling.

#### 24th: hyeongchan kim (writeup 412996)
- Front end: n_fft and window 1024, hop 320, 20 to 14000 Hz, 256 mels, top_db 80; 5 s clips.
- Model / weights: SED with efficientnet_b0 (eca_nfnet_l0 better CV but too slow).
- Labels: label smoothing 0.1; minor classes (<= 5 samples) in all folds.
- Loss: BCE on clipwise output (weight 1.0) + BCE on max of segment outputs (weight 0.5).
- Augmentations: OR-mixup on waveform, Gaussian and uniform noise, pitch shift, background noise, SpecAugment.
- Schedule: pretrain 2020/2021/2022 + XC, finetune 2023; 5 folds; AdamW + cosine, no warmup; 50 epochs; fp32.
- Inference: ONNX with graph optimisation + multiprocessing; 5 folds of one model (PyTorch fitted 4 in ~2 h).
- Reported effect (CV / public / private): b0 multiple losses 0.7720 / 0.82438 / 0.73641; b0 clipwise loss 0.7693 / 0.82402 / 0.73604; eca_nfnet_l0 single fold 0.7753 / 0.80731 / 0.71845.
- Did not work: secondary labels (hard, 0.3, 0.5), focal loss, 15 s clips, neighbour aggregation and threshold boosting postprocess.

#### 37th: Kirderf (writeup 412869)
- Front end: TensorFlow spectrograms on TPU (awsaf49 starter); params not stated.
- Model / weights: EfficientNetB1, B0, V1B1ns, V2M, V2S (TF), pretrained on BirdCLEF 2020 to 2022 + XC; BirdNET V2.3 TFLite (124 of 264 species), custom head and 5-fold XGB on BirdNET embeddings.
- Labels / loss: not stated (XGB multi:softprob, aucpr).
- Augmentations: time/freq masking, Gaussian noise, random crop/pad, CutMix, MixUp; checkpoint weight averaging over 2 to 5 checkpoints.
- Inference: CNNs ONNX-converted; 12 models; power-averaged weighted ensemble; non-bird BirdNET classes used to cut bird probs by 50% (no help for this metric).
- Reported effect (private / public): CNNs only .71621 / .81447; + BirdNET classifier .72391 / .81885; + BirdNET-emb head .72250 / .81873; + BirdNET-emb XGB .72459 / .81996; all .73132 / .82337 (post-deadline re-weighting).
- Did not work: non-bird down-weighting ("nothing of use here").

#### 592: DS@GT (CEUR paper-177, Miyaguchi, Zhong, Gustineli, Hayduk; no Kaggle writeup)
- Front end: BirdNET at 48 kHz, 3 s windows with 1 s stride; Bird-MixIT 4-source separation at 32 kHz on training audio; tracks chunked under 3 minutes.
- Model: BirdNET 320-d embeddings (and 3337-d logits) fed to logistic regression, MLP, SVM, XGBoost, Complement Naive Bayes.
- Labels: semi-supervised annotation; highest-energy separated source assigned the primary label if BirdNET max prob exceeds a threshold (e.g. 0.5), else no-call; datasets emb_v1 to v4 and post v1 to v7.
- Augmentations: interpolated pair/triplet tokens with multi-labels; current/next/track token concatenation.
- Schedule: scikit-optimize Bayesian search; XGBoost gpu_hist fit 5 min vs logistic regression 59 min.
- Inference: Kaggle notebook computing BirdNET embeddings, no separation at test time.
- Reported effect (public / private): logistic regression baseline 0.78541 / 0.68369; MLP 0.74014 / 0.62283; XGBoost interpolated pairs/triplets 0.79068 / 0.68181 (best public); variants 0.7489 to 0.78829 public; Complement NB 0.71093 / 0.59652. Baseline LR "notably better than the starter Kaggle notebook using the Google Research Bird Vocalization Classifier with a score of 0.72/0.61."
- Did not work: context tokens ("substantially lower performance"), concatenated tokens, logit-based model.

#### 763: Paul Nussbaum, PhD (writeup 451041; CEUR paper-178 not fetched)
- Front end: segmentation, feature extraction to 2-D grayscale with 8-bit quantization; mel/MFCC options in notebook; params not stated.
- Model: "simple sequential (not residual) convolutional AI".
- Labels / loss / schedule / augmentation: not stated.
- Technique: "reading the robot mind": filter-patch visualisation and pseudo-inverse reconstruction of inputs from each layer, including from a chosen output class.
- Inference: four public notebooks; export and runtime not stated.
- Reported effect: not stated (private 0.63456).

#### 772: Mihai Minut (CEUR paper-176, Minut, Simionescu, Iftene; no Kaggle writeup)
- Front end: 32 kHz, 5 s non-overlapping windows (160,000 samples); 128 mels, hop ceil(160000/128), 128x128 images; also raw 1-D waveforms.
- Model: 2-D CNNs from scratch, 1-D CNNs from scratch, EfficientNetV2B0 transfer learning.
- Labels / loss: binary cross-entropy with smoothed class weights.
- Augmentations: time warping, scaling (magnitude -0.1 to 0.1), shifting; offline mixup dataset of 100,000 items, min 264 per label; at least 20 samples per class; uniform background noise.
- Schedule: Adam LR 0.00001 to 0.000001; batch 64; up to 100 epochs, early stop after 20; 70:30 split.
- Inference: final = best 3 submitted models finetuned 3 x 3 epochs on validation data; best was a 1-D CNN with uniform noise.
- Reported effect: per-model scores are in image tables (not extractable); private 0.63115 from API.
- Did not work: augmentation "sometimes even being detrimental"; spectrogram pipeline "compromised" by a data problem.

### Cross-cutting notes for drafters

- **Inference export was the hidden battleground** under the 2 h CPU limit: ONNX (1, 5, 6, 10; also 20, 24, 37), OpenVINO (2, 7, 9; also 12), TorchScript/JIT (3, 4). Measured claims: OpenVINO ~40% faster (2); OpenVINO no faster than ONNX (6); OpenVINO only helps at small batch (3). Ensemble sizes ran from 2 models (6) to 19 (7).
- **More, cleaner xeno-canto data**: re-downloading XC beyond the 500-file cap or adding XC files (1, 2, 3, 4, 5); dedup by author + label (1). 7th explicitly used no external data beyond BirdCLEF 2021/2022.
- **Pretrain on past BirdCLEF species, finetune on 264**: 1, 2, 4, 5, 6, 8, 10 (2022 only), 9 (multi-round). Exceptions: 3 trained once on 659 classes; 7 found pretraining did not help.
- **Distillation from a stronger or same-size teacher**: 4 (Google Bird Vocalization Classifier, the headline gain), 7 (self-distillation, forward + reverse KL), 9 (round 2). 3 tried KD and dropped it.
- **Pseudo labels**: 3 (up to 8 species per chunk), 5 (XC hard PL), 9 (secondary labels at 0.5, "improved our score a lot"); 2 hand-labelled ~1,800 no-call candidates with no gain.
- **BirdNET**: used inside the model by 6 (frozen embeddings) and in 37; 2 listed it under "did not work"; 9's BirdNET blend scored best on private but was not selected. Host BirdNET 2.2 baseline: 0.771 public / 0.664 private.
- **Architecture split**: SED heads (1, 2 partly, 3 frequency-attention, 5, 10) vs 2021 2nd-place CNN (2 partly, 4, 6, 8; 12) vs plain CNN + attention head (7, 9). eca_nfnet_l0 appears in 1, 4, 8, 9, 10.
- **Mixup in many forms everywhere**: OR-mixup (1, 2), mixup p=1 (4, 5), `sumix` (7), geographic/resonance mixup (8), cutmix + mixup (9 via cutout, 10). Several teams found added background/colored noise useless (1 for ESC50, 6, 7).

### UNVERIFIED items in this section: 3

- 1st place training clip length: the overview paper says Volodymyr trained "on longer 30-second segments" with attention pooling, but the 1st-place writeup lists "5 second chunk" and says training on larger chunks did not help. **UNVERIFIED** which is correct (GitHub repo not fetched; no 1st-place paper exists).
- Nussbaum CEUR paper-178 body not fetched; the 763rd block is from the Kaggle writeup only. **UNVERIFIED** for anything beyond it.
- Minut et al. paper-176: per-model submission scores sit in image tables that did not extract; no per-technique numbers. **UNVERIFIED**.

Resolved since the first draft: Lasseck attention axis (paper-175 confirms frequency attention beats time attention); DS@GT author spelling (paper-177 says Zhong); paper-172/175/176/177 bodies now read.

## BirdCLEF 2024 (`birdclef-2024`)

### Facts

| Field | Value |
| --- | --- |
| Host | Cornell Lab of Ornithology (API); co-organized by Chemnitz University of Technology, Google Research, IISER Tirupati, K. Lisa Yang Center for Conservation Bioacoustics, LifeCLEF, Xeno-canto (Overview page) |
| Dates | Start 2024-04-03; entry and team-merger deadline 2024-06-03; final submission deadline 2024-06-10, 23:59 UTC (Timeline page; API deadline 2024-06-10T23:59:00Z) |
| Teams / competitors / submissions | 974 teams, 1,198 competitors, 30,118 submissions (API). The CLEF overview gives the same 974 teams and 30,118 runs, "nearly 1,200 competitors" |
| Prizes | USD 50,000 total (API): 1st $15,000, 2nd $10,000, 3rd $8,000, 4th $7,000, 5th $5,000, plus two best-working-note awards of $2,500 each (Prizes page). 15+10+8+7+5+2.5+2.5 = 50k |
| Metric | "a version of macro-averaged ROC-AUC that skips classes which have no true positive labels" (Evaluation page). One row per 5-second window (`row_id = soundscape_[id]_[end_time]`), 182 probability columns (data page). Per the CLEF overview, ROC-AUC is computed "independently for each class present in the test data and then average[d] over classes"; it is threshold-free and "indifferent to the positive/negative label balance [...] though values can be noisy for extremely rare classes." No padding rows (unlike the padded cMAP of 2021–2023, which the 7th-place writeup contrasts: "AUC treat every species equally and is very sensitive"). Random-score baseline 0.5 (overview) |
| Classes | 182 bird species (data page). Test labels: 13,701 labels covering 108 species, annotated on 10-second segments (overview), so roughly 74 of 182 classes are skipped by the metric (182 − 108, computed) |
| Training data | `train_audio`: Xeno-canto focal recordings resampled to 32 kHz ogg (data page); "over 25,000 recordings spanning 182 species" (overview). Extra Xeno-canto downloads allowed (overview) |
| Unlabeled data | `unlabeled_soundscapes` from the same recording locations as the test set (data page); 8,444 recordings, different dates from test (overview). New this year (overview) |
| Test set | Hidden; "approximately 1,100 recordings", 4 minutes each, ogg (data page); 1,073 soundscapes (overview). AudioMoth ARUs, 48 kHz, gain 40 dB, Anamalai and Palani hills, recorded March 2020 to January 2021 (overview) |
| Inference limit | CPU notebook ≤ 120 minutes; GPU submissions effectively disabled (1 minute); internet off; free public external data and pretrained models allowed (Code Requirements page; API maxCpuRuntimeMinutes 120, maxGpuRuntimeMinutes 1) |
| Public/private split | 35% public (API leaderboardPercentage); overview: "two-thirds of the test data was allocated to the private leaderboard and one-third to the public" |
| Other | Max team size 5, 5 submissions/day (API) |

### Final private leaderboard, top 10

| Rank | Team | Private | Public rank (score) | Writeup |
| --- | --- | --- | --- | --- |
| 1 | Team Kefir | 0.690391 | 4 (0.738566) | [team-kefir-1st-place-solution](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-kefir-1st-place-solution) |
| 2 | adsr (Mario Lasseck) | 0.690354 | 6 (0.727939) | [adsr-2nd-place-solution](https://www.kaggle.com/competitions/birdclef-2024/writeups/adsr-2nd-place-solution) |
| 3 | NVBird | 0.689970 | 3 (0.742124) | [nvbird-3rd-solution](https://www.kaggle.com/competitions/birdclef-2024/writeups/nvbird-3rd-solution) |
| 4 | Team Cerberus | 0.687770 | 1 (0.746911) | [team-cerberus-4th-place-solution-team-cerberus](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-cerberus-4th-place-solution-team-cerberus) |
| 5 | coolz | 0.687173 | 2 (0.743960) | [coolz-5th-solution](https://www.kaggle.com/competitions/birdclef-2024/writeups/coolz-5th-solution) |
| 6 | penguin46 | 0.687160 | 8 (0.720383) | [penguin46-6th-place-solution](https://www.kaggle.com/competitions/birdclef-2024/writeups/penguin46-6th-place-solution) |
| 7 | Team Unicorn (honglihang) | 0.683826 | 5 (0.728086) | [team-unicorn-7th-place-solution-for-the-birdclef-2](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-unicorn-7th-place-solution-for-the-birdclef-2) |
| 8 | kapenon | 0.679283 | 28 (0.696599) | [kapenon-8th-place-solution](https://www.kaggle.com/competitions/birdclef-2024/writeups/kapenon-8th-place-solution) |
| 9 | Aphysict | 0.678912 | 12 (0.714528) | [aphysict-9th-place-recap](https://www.kaggle.com/competitions/birdclef-2024/writeups/aphysict-9th-place-recap) |
| 10 | Tamo | 0.676226 | 23 (0.701316) | [tamo-10th-solution](https://www.kaggle.com/competitions/birdclef-2024/writeups/tamo-10th-solution) |

- The top three are separated by 0.000421 private AUC (0.690391 vs 0.689970); 1st and 2nd by 0.000037. Team Kefir: "it's just luck, as the difference between us and 2 or 3 places is negligible". The overview: "the top 10 systems differing by only 1.5% in their scores" (0.690391 − 0.676226 = 0.014165, computed).
- Risers into the top 10: kapenon public 28 → 8 (+20), Tamo 23 → 10 (+13), Aphysict 12 → 9 (+3). Fell out of the public top 10: Shiro & Yuanzhe 7 → 14, Human Torus Team 10 → 12, CoolCat 9 → 246 (private 0.649563). Public leader Team Cerberus 1 → 4; seven of the public top 10 stayed in the private top 10 (computed from the leaderboard file).
- The "lottery" tie: 214 teams share the identical private score 0.649998 at ranks 32 to 245 (computed from the leaderboard file; topic 511601 "Lottery competition rank 32th to 245th same score" by vipin20 exists, but the API returned no body text, so its argument is not quoted here). The CLEF overview gives the cause: many lower-ranked teams dropped "due to the influence of a highly effective public code notebook [...] which led to many ranks being assigned based on execution date" (notebook: https://www.kaggle.com/code/zulqarnainalipk/birdclef-2024-species-identification-from-audio). Team Epoch (best working note) sits at 247 with 0.649145, just below that block.

### All published writeups (17 Kaggle writeups found)

| Private rank | Team | Title / URL | One-line key idea |
| --- | --- | --- | --- |
| 1 | Team Kefir | [1st place solution](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-kefir-1st-place-solution) | CE-trained (softmax) EfficientNet-B0/RegNetY-008 on 10 s inputs, sigmoid at inference, `min()` ensemble, Google-classifier-filtered train data plus pseudo-labelled soundscapes, OpenVINO |
| 2 | adsr | [2nd place solution](https://www.kaggle.com/competitions/birdclef-2024/writeups/adsr-2nd-place-solution) | 6 EfficientNet-B0 models; unlabeled soundscape clips mixed into training samples with max(target, pseudo) labels, 3 pseudo-label rounds; checkpoint soups |
| 3 | NVBird | [3rd solution](https://www.kaggle.com/competitions/birdclef-2024/writeups/nvbird-3rd-solution) | Two-level distillation: big level-0 ensembles (incl. AVES, SED v2s) pseudo-label soundscapes; 14 fast EfficientViT-B0/MnasNet students in ONNX |
| 4 | Team Cerberus | [4th place solution](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-cerberus-4th-place-solution-team-cerberus) | Melspec CNNs + raw-signal CNN ensemble, 2.5 s shifted TTA, OpenVINO INT8, synthetic validation set, smoothing + cut-off post-processing; no pseudo labels |
| 5 | coolz | [5th solution](https://www.kaggle.com/competitions/birdclef-2024/writeups/coolz-5th-solution) | Raw waveform reshaped to a 2×1000×80 image for HGNet-B0, plus EfficientNet-B0 spectrogram and a fused model, OpenVINO |
| 6 | penguin46 | [6th Place Solution](https://www.kaggle.com/competitions/birdclef-2024/writeups/penguin46-6th-place-solution) | BirdCLEF 2023 2nd-place pipeline plus per-chunk pseudo-label loss and [0.1,0.2,0.4,0.2,0.1] smoothing with 0.2 global-mean blend; RMS-based crop sampling |
| 7 | Team Unicorn | [7th Place Solution](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-unicorn-7th-place-solution-for-the-birdclef-2) | BirdNET-mined soundscape clips, KD, Sumix, INT8, and a separate model on 66 rare species (unselected 3-subset run scored 0.690440 private) |
| 8 | kapenon | [8th place solution](https://www.kaggle.com/competitions/birdclef-2024/writeups/kapenon-8th-place-solution) | Pretrain on 2021–2023 non-target species, one pseudo-label round, Sumix, SED + CNN eca_nfnet_l0/EffNet-B0, OpenVINO |
| 9 | Aphysict | [9th place recap](https://www.kaggle.com/competitions/birdclef-2024/writeups/aphysict-9th-place-recap) | Contrastive Adversarial Domain (CAD) bottleneck: SupCon loss on train-vs-soundscape domain labels; no CV, public LB only |
| 10 | Tamo | [10th Solution](https://www.kaggle.com/competitions/birdclef-2024/writeups/tamo-10th-solution) | 3-stage training (2021–2024 → target → + unlabeled), SNR-mixed pseudo-labelled soundscapes at p=0.5, low-entropy top-10% filter (~+0.04 LB) |
| 11 | BestOverfitting | [11st solution](https://www.kaggle.com/competitions/birdclef-2024/writeups/bestoverfitting-11st-solution) | BirdCLEF 2023 4th-place model with EfficientNet-B0/B1/B2, 2021–2024 data + ff1010bird nocall, light aug, MixupV2 |
| 15 | InnerVoice | [Public 20th, Private 15th solution](https://www.kaggle.com/competitions/birdclef-2024/writeups/innervoice-public-20th-private-15th-solution) | Pretrain on BirdSet XCM + 2021–2023; uncertainty-driven pseudo-label selection (dropout-noisy vs eval cosine distance), ~21k frames |
| 18 | Moyashii | [18th place](https://www.kaggle.com/competitions/birdclef-2024/writeups/moyashii-18th-place) | Multi-Label Knowledge Distillation (L_MLD) loss; ensemble of four distilled students |
| 25 (self-reported) | aadityaporwal | [25th Place (Silver Medal solution)](https://www.kaggle.com/competitions/birdclef-2024/discussion/511564) | Ensemble of top public notebooks, started 10 days before deadline |
| 27 (self-reported) | not stated | [Solution based on EfficientNet Model](https://www.kaggle.com/competitions/birdclef-2024/discussion/511793) | Generic EfficientNet explainer; little method detail |
| 31 | Sietse Schröder | [31st place solution](https://www.kaggle.com/competitions/birdclef-2024/writeups/sietse-schr-der-31st-place-solution) | Equal-weight ensemble of two public notebooks + 75/25 file-average blend |
| 247 | Team Epoch | [Team Epoch, Best working notes](https://www.kaggle.com/competitions/birdclef-2024/writeups/team-epoch-team-epoch-best-working-notes) | Pointer to award-winning working note on domain shift + ablations; code at https://github.com/TeamEpochGithub/iv-q4-birdclef-2024 |

External team writeups (CEUR-WS Vol-3740, fetched index):
- 2nd, Lasseck: "Improving Bird Recognition using Pseudo-Labeled Recordings from the Target Location", https://ceur-ws.org/Vol-3740/paper-199.pdf
- 7th, Lihang Hong: "Domain Adaption for Birdcall Recognition: Progressive Knowledge Distillation with Semi-Supervised and Self-Supervised Soundscape Labeling", https://ceur-ws.org/Vol-3740/paper-198.pdf
- 247th, Team Epoch (Witting, de Heer, Lim, Kopar, Sándor): "Addressing the Challenges of Domain Shift in Bird Call Classification for BirdCLEF 2024", https://ceur-ws.org/Vol-3740/paper-211.pdf (best-working-note award)
- DS@GT (Miyaguchi, Cheung, Gustineli, Kim): "Transfer Learning with Pseudo Multi-Label Birdcall Classification for DS@GT BirdCLEF 2024", https://ceur-ws.org/Vol-3740/paper-202.pdf (best-working-note award; private rank not stated)
- Konstantin Dmitriev: "Methods for Training Convolutional Neural Networks to Identify Bird Species in Complex Soundscape Recordings", https://ceur-ws.org/Vol-3740/paper-193.pdf
- Aaditya Porwal: "Bird-Species Audio Identification, Ensembling of EfficientNet-B0 and Pre-trained EfficientNet-B1 model", https://ceur-ws.org/Vol-3740/paper-204.pdf
- TUC Media Computing (Sampathkumar, Schlosser, Kowerko): "TUC Media Computing at BirdCLEF 2024: Improving Birdsong Classification Through Single Learning Models", https://ceur-ws.org/Vol-3740/paper-206.pdf
- Code repos: 3rd (three repos, below), 4th (two repos, below), Team Epoch (above).

### Decision logs, ranks 1 to 3

#### 1st: Team Kefir (chemrovkirill, arsenypoyda)
URL: https://www.kaggle.com/competitions/birdclef-2024/writeups/team-kefir-1st-place-solution

Two-person team using only Kaggle kernels ("we have no computation resources"). Only 2024 data: `train_audio` cleaned of duplicates and filtered by the Google bird-vocalization classifier, plus `unlabeled_soundscapes` pseudo-labelled by an ensemble of the Google classifier and their own train-audio-only models. Inputs are 10 s (two adjacent 5 s chunks with averaged labels), mel 1×128×640 (n_fft 1024, hop 500, n_mels 128, fmin 40, fmax 15000, power 2). Backbones: ImageNet `efficientnet_b0` and `regnety_008`. Trained as a multiclass problem with CrossEntropy (softmax), AdamW, cosine LR, lr 1e-3 to 3e-3, 7–12 epochs, batch 96, ~2 h per model on a P100. Inference: sigmoid on logits, each 5 s chunk predicted from a centred 10 s window, chunk averaging, ensemble with `min()` reduction, OpenVINO with fixed input; one model ~18 min, 6-model ensemble ~2 h. Final selected: mean of 3 EffNet-B0 + 3 RegNetY (0.690391 private); unselected mean[min(3 b0), min(3 regnety)] scored 0.691749 private. "correlation of public and private score is 0.96."

| # | Observation | Hypothesis | Experiment | Evidence (CV / public / private) | Decision | Quote |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Random fold0 scored much better than other folds | Fold0 has lower signal-strength statistics; loud/noisy audio harms | Computed std/var/rms/pwr per fold; built ensembles from fold0 and the 0.8 quantile of `T = std + var + rms + pwr` | not stated numerically | Use fold0 + 0.8-quantile subset instead of folds 0–4 | "Seemingly, noisy and too loud audio harms the models." |
| 2 | Baseline used softmax at inference | Sigmoid better suits a per-class AUC metric | Swap softmax for sigmoid at inference | private 0.544028 → 0.588338; public 0.599798 → 0.628777 | Keep CE training, sigmoid inference | "in the inference, we do not use softmax and pass logits through sigmoid" |
| 3 | BCE worse than CE | Train data is effectively single-label among 182 classes | BCE, BCE with pos weights, focal loss vs CE | listed under "Noticeable decrease in score" | CE only | "BCE shows significantly worse results than CE" |
| 4 | Domain gap to soundscapes | Pseudo-labelled in-domain soundscapes help | Add pseudo-labelled `unlabeled_soundscapes` | private 0.615368 → 0.639777; public 0.670460 → 0.687000 | Keep; balance by cutting audio into 60 s segments (private 0.649936) | "we divide the audio into X-second segments that are considered as separate files" |
| 5 | Some train chunks may contain no bird | Filter by Google classifier agreement | Drop chunks whose classifier argmax ≠ primary label; swap to secondary label when it matches | private 0.642781 → 0.655190; public 0.695215 → 0.703051 | Keep; add classifier pseudo labels at coefficient 0.05 | "maybe there is no bird sound or it has a bad quality" |
| 6 | 5 s windows crop chirps | 10 s context captures full chirps | 10 s input, centred on the target chunk at inference | private 0.655190 → 0.670410; public 0.703051 → 0.716058 | Keep 10 s input | "a 10-second chunk provides processing of full chirps or full periods of chirps" |
| 7 | Sigmoid on CE models is noisy | `min()` across models suppresses uncertain predictions | 5× b0 mean vs min ensemble | mean 0.686169 / 0.724319 vs min 0.688977 / 0.734945 (private / public) | min reduction | "`min()` just lowers uncertain predictions" |
| 8 | Extra Xeno-canto data | Could help | Several filtering schemes (Google classifier, BirdNET, quantile T) | listed under "Noticeable decrease" | No extra data | "The best solution is not to use additional data… The private score also proves it." |
| 9 | 183rd "nocall" class | Help with empty chunks | Add nocall from external data | no public gain; private 0.655 → 0.671 seen only after deadline | Not used in final (listed under "Negligible change") | "There was no improvement in the public score." |

Links: inference notebook https://www.kaggle.com/code/chemrovkirill/birdclef-2024-1st-place-inference. No paper or repo linked.

#### 2nd: adsr (Mario Lasseck, mariotsaberlin)
URL: https://www.kaggle.com/competitions/birdclef-2024/writeups/adsr-2nd-place-solution

Solo. After last year's methods failed to transfer (stuck below 0.64 single / 0.69 ensemble public), restarted from the public notebook by salmanahmedtamu (eca_nfnet_l0, 256×256 mel, BCE+focal, first 5 s only). Switched to `tf_efficientnet_b0_ns` with 5 dropout layers before the fc layer, lr 1e-3, 3 warmup epochs, 50 epochs, varied mel params, time/frequency stretching by resizing image parts, and checkpoint soups (averaging epochs 13–50 checkpoints that improve any of LRAP, cMAP, F1, AUC). Key step: pseudo labels from the best ensemble on unlabeled soundscapes; random 5 s soundscape segments mixed into training samples with 25–45% probability, amplitudes scaled by `10**uniform(ampExpMin, ampExpMax)`, target = elementwise max(train target, pseudo label). Three pseudo-label cycles. Final ensemble: stage-2 ensemble of 6 models, mean of sigmoid probabilities, then neighbour smoothing (±1 window, factor 0.5).

| # | Observation | Hypothesis | Experiment | Evidence | Decision | Quote |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Last year's models/tricks did not transfer; CV gains did not show on LB | not stated | Restart from public notebook baseline | single 0.65/0.66 public | New baseline | "Almost all attempts that improved local CV didn't improve or even decreased public LB score" |
| 2 | Baseline inference > 1 h | Smaller backbone + images allow larger ensembles | EffNet-B0 with smaller images | inference < 12 min per model at ~0.65 AUC; LB unstable 0.62–0.66 | Switch to EffNet-B0 | "results were pretty unstable regarding LB score (0.62-0.66)" |
| 3 | Early stopping unstable | Averaging checkpoints stabilises | Checkpoint soup over epochs 13–50 | not stated numerically | Use soups | "This led to more stable and sometimes even better LB scores." |
| 4 | Train/test domain shift | Mixing target-domain clips with pseudo labels adds noise augmentation, data, and distillation | Stage 0 → 1 → 2 → 3 pseudo-label rounds | ensemble public/private: 0.70065/0.61738 → 0.71090/0.67084 → 0.72528/0.69035 → 0.71716/0.69527 | Select stage 2 (best public); stage 3 needed label normalization | "This cycle was repeated 3 times to iteratively improve model/ensemble performance." |
| 5 | Stage 3 best on private but not public | not stated | Compared submissions | stage 3 private 0.69527 > stage 2 0.69035 | Did not select stage 3 | "the stage 3 ensemble was not selected for final ranking because public LB score unfortunately didn't show the expected improvement" |
| 6 | Diversity needed | Vary mel params, image size, pseudo-label chance, amplitude range | 6 models (table) | best single model 1: 0.73270 public / 0.68521 private, ~50 min | Ensemble 6 with 2 h timer | "Setting a 2h timer to prevent submission timeouts for larger ensembles" |

Links: inference notebooks https://www.kaggle.com/code/mariotsaberlin/bc24-2nd-place-refactored (6 models) and https://www.kaggle.com/code/mariotsaberlin/bc24-2nd-place-refactored-2models; working note https://ceur-ws.org/Vol-3740/paper-199.pdf.

#### 3rd: NVBird (cpmpml, christofhenkel, theoviel)
URL: https://www.kaggle.com/competitions/birdclef-2024/writeups/nvbird-3rd-solution

Data: 2024 plus forum-shared Xeno-canto extras and previous-years records for the same species, capped at 500 records per species (most recent), rare classes upsampled to ≥10 per fold. Training crop: random 5 s within the first or last 6 s; waveform std-normalised; additive mixup (max of primary labels). Level 0 (no CPU constraint): EfficientViT b0/b1/m3, many small CNNs, SED tf_efficientnetv2_s, AVES base/large; used to pseudo-label 5 s soundscape clips. Level 1 students: EfficientViT-B0 and MnasNet-100 on 224×224 log-mel, ONNX (5 folds in 40 min), shared mel params so mel is computed once. Batch 128 + 192 pseudo-labelled clips per batch (or 128 random). BCEWithLogits with secondary-label loss masked to zero. Final: 14 weights via 3 per-member pipelines; post-processing with soundscape-max boost and [0.1,0.2,0.4,0.2,0.1] smoothing.

| # | Observation | Hypothesis | Experiment | Evidence | Decision | Quote |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | CPU limit binds submission, not pseudo-label generation | Distil big ensembles into fast students | Level-0 ensembles label soundscapes, level-1 students trained on them | final 0.689970 private / 0.742124 public | Two-level pipeline | "When ensembling several models larger than the ones used at second level we perform what is known as model distillation." |
| 2 | Adding all extra data causes imbalance | Cap per class | 500 records per species | not stated numerically | Cap at 500 | "adding all extra data leads to severe class imbalance that was detrimental" |
| 3 | Secondary labels' timing is unknown | Mask their loss | Secondary-label loss × 0 | about +0.01 LB | Keep masking | "Masking secondary label loss improves LB by about 0.01." |
| 4 | Soundscape-level presence signal | Bird present anywhere raises per-slice probability | `P + (P_max + P.mean() - P_max.mean()) * 0.8` | +0.02 public initially; post-deadline +0.004 on best unselected, −0.002 on best selected | Used, but flagged as not working in the end | "One thing that seemed to work great and didn't in the end" |
| 5 | Neighbour context | Smooth with ±2 clips | conv kernel [0.1,0.2,0.4,0.2,0.1] | +0.01 on best selected sub | Keep | "it had a larger impact of +0.01 on our best selected sub" |
| 6 | AVES gave public gains | not stated | Include AVES in level 0 | about +0.01 public each time; "detrimental on private" | Included in final pipelines 2 and 3 | "improved public LB by about 0.01 each time it was used, but appeared to be detrimental on private LB" |
| 7 | OpenVINO ~2× faster than PyTorch, ONNX ~10% | not stated | Compare runtimes | OpenVINO about 0.01 drop vs ONNX | ONNX | "we noticed a drop of about 0.01 when using Openvino compared to ONNX" |
| 8 | No reliable local validation | not stated | Train CV and per-year past train/test study | "results were quite inconclusive" | Selection by public LB; missed single models > 0.70 private | "We had individual models submitted with private scores above 0.70, but we did not include them" |

Links: https://github.com/jfpuget/birdclef-2024, https://github.com/ChristofHenkel/kaggle-birdclef24-3rd-place-solution-dieter, https://github.com/TheoViel/kaggle_birdclef2024, notebook https://www.kaggle.com/cpmpml/birdclef-2024-inf-ens-08. Papers cited: EfficientViT (https://arxiv.org/pdf/2205.14756, https://arxiv.org/pdf/2305.07027); AVES (https://github.com/earthspecies/aves).

### Ranks 4 to 10 scorecards

| Rank / team | Backbones | Front end | Head / pooling | Augmentation | Pseudo-label rounds | Distillation | Export | Ensemble vs time | Did not work |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 Team Cerberus | seresnext26ts, rexnet_150 (Model A, 2021–2023 pretrained), inception-next-nano (B), tf_efficientnet_b0_ns raw-signal (C) | A: n_mels 128, n_fft 2048, fmin 0, fmax 16000, hop 627, top_db 80; random 15–20 s train crops. C: first 5 s at 16 kHz reshaped 80000 → 625×128 | A: 2023-2nd-place style; B: attention head; C: SED head | Background noise, gain, noise, Gaussian/pink noise, mixup; B adds Sumix; C adds cutmix, random volume, 50 hand-annotated background segments | None ("Pseudo labeling using unlabeled data" under didn't work) | not stated | OpenVINO + INT8 PTQ (nncf, head excluded), 30–40% faster; used in only one final sub | Weighted mean 0.15B+0.25A(rexnet)+0.3A(seresnext)+0.3C plus geometric mean term; 2.5 s shifted TTA; smoothing + cut-off (halve if ≤0.10 in all 48 bins): final 0.7469 / 0.6877 | Pseudo labels, data cleaning, PCEN, CWT/CQT/VQT, trainable frontends (LEAF etc.), MobileNetV4, BirdNET embeddings. Synthetic validation set (Xeno-canto clips over soundscape noise) |
| 5 coolz | HGNet-B0 (raw), EfficientNet-B0 (spectrum), fused raw+spectrum | Raw: 160000 samples → 2×1000×80; mel n_mels 512, n_fft 4096, hop 512, fmax 16000, top_db 80; fused resized to 256×256 | Concatenated features + fc (fused model); otherwise not stated | XY cutout (spectrum), mixup p=1 | Not used ("2024 data" only) | not stated | OpenVINO | 0.5 raw + 0.4 spec + 0.1 fused: 0.743960 / 0.687173 | not stated |
| 6 penguin46 | resnet18d, resnet34d, efficientnetv2s | not stated (based on 2023 2nd-place pipeline) | Multi-chunk forward; max aggregation for labelled data, per-chunk loss for pseudo data | not stated | 1 (soft labels; hard threshold did not help) | not stated | not stated | not stated; smoothing + 0.2 global mean gave +0.014–0.016 | Hard pseudo labels; extra training data cost ~0.02 public (one final sub still used it) |
| 7 Team Unicorn | SED tf_efficientnetv2_s_in21k (all), SED seresnext26t_32x4d (66 rare species), CNN resnet34d | not stated (2023 2nd-place scheme) | SED attention + CNN | Sumix | BirdNET (threshold 0.3, 15 s clips) mining + 1 round with own models | 2023 4th-place KD scheme (0.68 → 0.70 baseline) | OpenVINO INT8 for SED encoder (100 → 80 min); CNN not quantized (−0.01) | 3 models, logit + rank average | Adding validation data (−0.01), species weights, India geo weighting, sampler reweighting, BirdNET and bird-vocalization-classifier embeddings |
| 8 kapenon | eca_nfnet_l0 (SED and CNN), tf_efficientnet_b0.ns_jft_in1k SED | 32 kHz, n_fft 1095, hop 500, fmin 40, fmax 15000, n_mels 128 | SED + simple 2D CNN | Noise injection, Gaussian/pink noise, volume, freq/time masking, flip; Sumix in final stage | 1 (step 1 model labels soundscapes) | not stated (KD listed as insufficiently tested) | OpenVINO, ~90 min | 3 models, logit ensemble | Multi-round PL, SED variants, 1D models, TTA, heavy aug (insufficiently tested) |
| 9 Aphysict | eca_nfnet_l0 ×2, tf_efficientnetv2_b0, rexnet_100 | not stated | Bottleneck layer (1024) + CAD SupCon loss on domain labels | Cutmix and mixup only | not stated | Tried on train data, did not work | not stated | 4-model ensemble; best unselected 2× nfnet at 0.68 private | Pretraining on 2022/23, KD, Entmin, DANN, focal with CAD |
| 10 Tamo | tf_efficientnetv2_b0, b3 | single-channel spectrogram, other params not stated | not stated | SNR-based mixing of pseudo-labelled soundscapes, p=0.5 | 1 (lowest-entropy top 10% of segments) | not stated | not stated | not stated | not stated |

### Organizer recap, CLEF working notes, and external sources

- Host topic 506779 (https://www.kaggle.com/competitions/birdclef-2024/discussion/506779), "BirdCLEF working notes - Announcing the winners": 11 working notes submitted, 8 accepted. Best-working-note winners ($2,500 each): DS@GT (Miyaguchi, Cheung, Gustineli, Kim), "Transfer Learning with Pseudo Multi-Label Birdcall Classification for DS@GT BirdCLEF 2024", and Team Epoch (Witting, de Heer, Lim, Kopar, Sándor), "Addressing the Challenges of Domain Shift in Bird Call Classification for BirdCLEF 2024". Notes 4 to 8 pages; award "independent of the final score"; timeline: notes due June 21, peer review June 22–28, acceptance July 1, camera-ready July 8, winners announced July 25 (moved from July 22).
- Team Epoch topic 523375 (private rank 247): links the working note PDF on GitHub and code (https://github.com/TeamEpochGithub/iv-q4-birdclef-2024); note covers architectures, augmentations, "an analysis on the domain shift problem, with possible solutions and a detailed ablation study." The overview reports their best runs at 0.651 private / 0.738 public (the overview footnote says working-note maxima can differ from official selected scores).
- CLEF overview (fetched): Kahl, Denton, Klinck, Ramesh, Joshi, Srivathsa, Anand, Arvind, Cp, Sawant, Vv, Glotin, Goëau, Vellinga, Planqué, Joly, "Overview of BirdCLEF 2024: Acoustic identification of under-studied bird species in the Western Ghats", CEUR-WS Vol-3740 (Working Notes of CLEF 2024), https://ceur-ws.org/Vol-3740/paper-184.pdf. What it says:
  - Two changes from prior years: the skip-empty-class macro ROC-AUC and "inference was limited to two CPU hours"; the CPU cap is also a "side effect is reducing the impact of ensembling".
  - Top themes from write-ups: pseudo-labelling of the unlabeled data, time-shifted TTA, diverse ensembles. It frames pseudo-labelling as both source-free domain adaptation and distillation: "many of the top teams used models too slow for submission (such as the Google Perch classifier) or larger ensembles to produce pseudo-labels".
  - "two competitors (in 4th and 5th place) produced a raw-waveform model" and were "the highest-ranking competitors who did not use pseudo-labeling".
  - Singles out 1st place's single-class cross-entropy and 9th place's CAD bottleneck.
  - Shake-up: "While the top teams largely maintained their positions, many lower-ranked teams experienced significant drops" due to a public notebook (see lottery tie above).
  - Working-note summaries with scores: Dmitriev 0.684 public / 0.6374 private; Hong 0.681 private (0.695 public); Witting et al. 0.651 / 0.738; Lasseck 0.728 public / 0.690 private; Kumar et al. (ViT/DeiT) 0.629 private (0.638 public); Miyaguchi et al. 0.586 private (0.556 public); Porwal 0.653 private / 0.663 public. The overview text says "We accepted seven working notes" while the host topic says 8 accepted; the Vol-3740 index lists 7 participant BirdCLEF notes (it includes TUC Media Computing, not Kumar et al.).
- Top-10 team working notes in CEUR: 2nd (Lasseck, paper-199) and 7th (Hong, paper-198). URLs listed above. None found for 1st, 3rd, 4th, 5th, 6th, 8th, 9th, 10th.

### Per-writeup technique blocks (19 blocks covering all 17 Kaggle writeups + 3 CEUR working notes; Team Epoch Kaggle topic and note share one block)

Field order in every block: front end; model; head; labels; loss; augmentation; training; pseudo-labels / distillation; inference; reported effects; did not work.

#### 1st, Team Kefir (Kaggle writeup 512197)
- Front end: 32 kHz (data page); 10 s input built from two adjacent 5 s chunks; n_fft 1024, hop 500, n_mels 128, fmin 40, fmax 15000, power 2, image 1×128×640; cyclic padding for short audio; no PCEN/CQT.
- Model: `efficientnet_b0` and `regnety_008`, ImageNet pretrained.
- Head: plain backbone classifier ("pure backbones"); SED and 2021-2nd-place CNN head rejected.
- Labels: duplicates removed; chunks dropped if Google classifier argmax ≠ primary label; primary replaced by secondary when the classifier matches it; with secondaries: primary 0.5, remaining 0.5 split evenly; Google-classifier pseudo labels added at coefficient 0.05; no rating filter stated.
- Loss: CrossEntropyLoss (softmax).
- Augmentation: random audio segment, XY masking, horizontal cutmix (parameters not stated).
- Training: AdamW, CosineAnnealingLR, lr 1e-3 to 3e-3, 7–12 epochs, batch 96, ~2 h per model on a Kaggle P100; fold0 plus 0.8 quantile of `T = std + var + rms + pwr` instead of folds 0–4; audio cut into 60 s segments (tried 20/30/60) to balance train vs soundscapes.
- Pseudo-labels / distillation: one labelling of `unlabeled_soundscapes` by Google classifier + own train-audio-only models; no further rounds stated.
- Inference: OpenVINO, fixed input; joblib-parallel mel, all mels kept in RAM; target 5 s chunk plus 2.5 s each side; sigmoid on logits; chunk averaging; `min()` ensemble; ~18 min per model, 6 models ~2 h; final mean of 3 b0 + 3 regnety.
- Reported effects: full step table in the decision log (baseline 0.544028 private / 0.599798 public to 0.690391 / 0.729178); public/private correlation 0.96.
- Did not work: nocall class (private 0.655 → 0.671 only post-deadline), mel normalization, 224×224, 15 s input, softmax temperature, SWA/EMA, pretraining on previous years, BCE/focal, mixup/noise/blur/flip/1D augs, STFT, extra Xeno-canto, high-coefficient train pseudo labels, train 10 s/infer 5 s, call detectors, multistage training.

#### 2nd, adsr / Mario Lasseck (Kaggle writeup 512340)
- Front end: first 5 s of each recording only; per-model mel: n_mels 128/64, hop 512/1024, images 256×256, 128×128, 64×128, 64×64 (model table); baseline n_fft 2048, fmin 20, fmax 16000; 3-channel resized mel images.
- Model: `tf_efficientnet_b0_ns`.
- Head: GeM pooling (baseline) plus 5 dropout layers before fc.
- Labels: 1.0 for primary and secondary species; combined with pseudo label by elementwise max; pseudo labels normalized to 0…1 after round 2.
- Loss: average of BCE and focal loss.
- Augmentation: HorizontalFlip, CoarseDropout, in-batch mixup, local/global time and frequency stretching by resizing; soundscape mixing at 25–45% with `ampFactor = 10**(random.uniform(ampExpMin,ampExpMax))` (ampExpMin −0.5 or −1.0, ampExpMax 0.1 or 0.2).
- Training: AdamW (working note), one-cycle cosine, peak lr 1e-3, 3 warmup epochs, 50 epochs, batch 64 (baseline); 5 or 10 folds, one fold per model; checkpoint soups over epochs 13–50.
- Pseudo-labels / distillation: 3 rounds from ensembles; framed as distillation.
- Inference: multithreaded preprocessing, shared mel versions, 2 h timer; mean of sigmoid probs over 6 models, then ±1 window added with factor 0.5; per-model ~50/50/17/12/12/11 min.
- Reported effects: stage table in decision log; best single model 0.73270 public / 0.68521 private.
- Did not work: "Too many things"; last year's models at first.

#### 2nd, Lasseck CEUR working note (paper-199, fetched)
- Front end: all audio resampled to 32 kHz mono; otherwise as Kaggle writeup.
- Model / head / loss / aug / training: as Kaggle writeup; folds "5 or 8 stratified randomized folds" by primary species.
- Pseudo-labels: "8444 unlabeled soundscapes form a large set of 401947 soft pseudo labels"; mixed at 25–45%.
- Inference: timer stops at "approximately 118 minutes" and masks unfinished models/file parts before averaging; test audio total "3 days, 1 hour and 20 minutes in 2024" vs "1 day, 9 hours and 20 minutes in 2023".
- Reported effects: models 1+2 alone reach 69.694% private AUC, above the 1st-place 69.0391%; 2023 SED with frequency-band attention plus pseudo labels gives best single model 69.701% private.
- Did not work: not stated beyond the writeup.

#### 3rd, NVBird (Kaggle writeup 511905)
- Front end: log mel sized to 224×224 or 288×288 (SED v2s at 128×313); waveform normalized to std 1; random 5 s crop within first or last 6 s; short clips padded so signal centre is at 2–3 s; same mel params across all submitted models.
- Model: level 0: EfficientViT b0 (224) / b1 (288) / m3, EfficientNets, MobileNets, TinyNets, MnasNets, MixNets, SED tf_efficientnetv2_s_in21k, AVES base/large (waveform); level 1: efficientvit_b0 and mnasnet_100.
- Head: image classifiers; SED for the v2s models.
- Labels: primary labels as targets; secondary-label loss multiplied by 0; pseudo-labelled soundscapes get no secondaries; no label smoothing; ≤500 records per species, ≥10 per class per fold.
- Loss: BCEWithLogitsLoss.
- Augmentation: 1 s time shift and additive mixup (max of primary labels); SED models use 2023 2nd-place augs.
- Training: AdamW or Ranger; e.g. level 0 30 epochs, level 1 88 epochs; batch 128 + 192 soundscape clips (48×4) or + 128 random pseudo clips; most models 5 seeds on full data.
- Pseudo-labels / distillation: one level-0 → level-1 distillation per pipeline (3 pipelines).
- Inference: ONNX, 5 folds of effvit-b0 in 40 min; 14 weights; soundscape-max boost `P + (P_max + P.mean() - P_max.mean()) * 0.8`; smoothing kernel [0.1, 0.2, 0.4, 0.2, 0.1].
- Reported effects: secondary masking ~+0.01 LB; max boost +0.02 public initially, +0.004 / −0.002 post-deadline; smoothing +0.01; AVES ~+0.01 public but worse private; OpenVINO ~2× speed but ~0.01 drop vs ONNX.
- Did not work: reliable local validation, many augmentations, AVES on private, max post-processing, model selection (singles > 0.70 private left out).

#### 4th, Team Cerberus (Kaggle writeup 511845)
- Front end: Model A: n_mels 128, n_fft 2048, fmin 0, fmax 16000, hop 627, top_db 80, random 15–20 s train crops, first 5 s validation; Model B: random 5 s; Model C: first 5 s, 32 → 16 kHz, 80000 samples reshaped to 625×128; tried PCEN, CWT, CQT, VQT (did not work).
- Model: A `seresnext26ts`, `rexnet_150` (2021–2023 pretrained); B `inception-next-nano`; C `tf_efficientnet_b0_ns`.
- Head: A 2023-2nd-place pipeline; B attention head; C SED head.
- Labels: duplicates removed (C); minority classes upsampled to 15 (C); class sampling weights from 2023 1st place (A); author-grouped stratified 5-fold (C).
- Loss: BCE (A), focal (C).
- Augmentation: AddBackgroundNoise (honglihang dataset), gain, noise injection, Gaussian, pink noise, mixup; B + Sumix; C + 50 annotated soundscape background segments, random volume, cutmix.
- Training: not stated (epochs/LR).
- Pseudo-labels / distillation: none.
- Inference: OpenVINO + INT8 PTQ (nncf, subset_size 600, head and global pool excluded) 30–40% faster, in one final sub only; 2.5 s shifted TTA; weights 0.15B + 0.25A(rexnet) + 0.3A(seresnext) + 0.3C + 0.3·sqrt(A_rexnet·C); moving-average smoothing; cut-off halving if ≤0.10 in all 48 bins.
- Reported effects: weighted mean 0.717 / 0.667 → +TTA 0.731 / 0.676 → +geo 0.732 / 0.677 → +smoothing 0.741 / 0.685 → +cut-off 0.7469 / 0.6877 (final); max-with-neighbours 0.749 / 0.689 unselected (25% chance of decrease in tests).
- Did not work: pseudo labels, cleaning/hand-labelling, novel losses, Manifold Mixup, D-Mixup, PCEN, CWT/CQT/VQT, LEAF and trainable frontends, reparameterized model, MobileNet V4, BirdNET embeddings.

#### 5th, coolz (Kaggle writeup 511535)
- Front end: raw: 5 s × 32 kHz = 160000 samples reshaped bs×2×1000×80; spectrum: n_mels 512, n_fft 4096, hop 512, fmin 0, fmax 16000, normalized, AmplitudeToDB top_db 80; fused model resizes mel to 256×256; wave divided by max if max > 1.
- Model: hgnetb0 (raw), efficientnetb0 (spectrum), hgnetb0+effb0 fused.
- Head: fused model concatenates features then fc; others not stated.
- Labels: not stated. Loss: BCEWithLogitsLoss.
- Augmentation: XY cutout (spectrum), mixup p=1.
- Training: random 5 s train, first 5 s validation; 2024 data only; other schedule not stated.
- Pseudo-labels / distillation: none stated.
- Inference: OpenVINO; weights 0.5 + 0.4 + 0.1; runtime not stated.
- Reported effects: raw 0.720354 / 0.666671; spectrum 0.708198 / 0.672360; fused 0.698408 / 0.660503; ensemble 0.743960 / 0.687173.
- Did not work: not stated.

#### 6th, penguin46 (Kaggle writeup 511527)
- Front end: 32 kHz resampled and cached to disk; other mel params not stated (2023 2nd-place base); RMS-based crop sampling.
- Model: resnet18d, resnet34d, efficientnetv2s.
- Head: multi-chunk forward; labelled data aggregated by max over chunks; pseudo data per-chunk.
- Labels: soft pseudo labels; hard thresholding did not help.
- Loss: CE or BCE weighted (code supports both; which was final not stated).
- Augmentation: not stated.
- Training: tuned on public LB; reduced submissions; other params not stated.
- Pseudo-labels / distillation: 1 round stated.
- Inference: smoothing [0.1, 0.2, 0.4, 0.2, 0.1], then 0.8·value + 0.2·per-species mean; runtime not stated.
- Reported effects: pseudo labels +0.02–0.03 public, +0.015–0.04 private before ensemble; post-processing +0.014–0.016 both LBs; RMS sampling +0.010 ("RMS sampling > using first 5sec > random sampling").
- Did not work: CV; extra training data ~0.02 worse public (still used in one final sub); hard pseudo labels.

#### 7th, Team Unicorn (Kaggle writeup 511540)
- Front end: not stated in writeup (see CEUR block); 15 s clips mined from soundscapes.
- Model: SED tf_efficientnetv2_s_in21k (all species), SED seresnext26t_32x4d (66 rare species), CNN resnet34d (all).
- Head: SED attention; CNN with simple pooling.
- Labels: Xeno-canto extra data collected; equal per-species sampling.
- Loss: not stated in writeup (see CEUR block).
- Augmentation: Sumix.
- Training: not stated in writeup.
- Pseudo-labels / distillation: BirdNET (181/182 species) and Google classifier (for niwpig1) extraction at threshold 0.3; second extraction with own models; 2023 4th-place KD.
- Inference: OpenVINO INT8 (nncf, subset_size 300, MIXED preset) on SED encoder, 100 → 80 min for v2s; logit average + rank average of 3 models.
- Reported effects: baseline 0.65 → extraction 0.68 → KD 0.70; rare-species model beat all-species on 43 of 66 species; unselected 3-subset run 0.690440 private; CNN quantization −0.01.
- Did not work: adding validation data (−0.01), species weights for label/covariate shift, India geo weighting, sampler reweighting, author+label dedupe, BirdNET / bird-vocalization-classifier embeddings.

#### 7th, Lihang Hong CEUR working note (paper-198, fetched)
- Front end: n_mels 128, 0–16000 Hz, window 2048; hop 417 (SED v2s) or 627 (SED seresnext, CNN resnet34d).
- Labels: semi-supervised set "34829 audio clips are extracted from 5162 soundscapes"; self-supervised set "67260 audio clips are extracted from 6654 soundscapes".
- Loss: `0.1 · hard target loss + 0.9 · soft target loss`, hard = BCELoss, soft = KLDivLoss · T², T = 20.
- Sampling: uniform per-species vs uniform with 10× weight for Western Ghats and unlabeled audio.
- Reported effects (public / private): SED v2s weakly labeled 0.651293 / 0.637508; + semi-supervised soundscapes 0.680923 / 0.653730; + KD 0.696951 / 0.667098; + self-supervised 0.701729 / 0.675409; SED seresnext 0.694686 / 0.681450; CNN resnet34d 0.694892 / 0.671009. Geo-weighted sampling 0.679231 / 0.658835 vs uniform 0.696951 / 0.653730 (the paper's Table 4 uniform private differs from its Table 3).
- Augmentation / training schedule / inference: not stated in the extracted text beyond the writeup (overview credits MixUp and CutMix).

#### 8th, kapenon (Kaggle writeup 511528)
- Front end: 32 kHz, n_fft 1095, hop 500, fmin 40, fmax 15000, n_mels 128; 5 s clips.
- Model: SED eca_nfnet_l0, SED tf_efficientnet_b0.ns_jft_in1k, 2D CNN eca_nfnet_l0.
- Head: SED and simple CNN.
- Labels: secondary labels as 1.0; Google classifier used to keep foreground chunks; ff1010bird nocall added in step 2.
- Loss: FocalLossBCE (salmanahmedtamu baseline).
- Augmentation: NoiseInjection, GaussianNoise, PinkNoise, RandomVolume, FrequencyMasking (2 bands), TimeMasking (2 bands), RandomFlip; simple mixup in step 1; Sumix in step 2.
- Training: step 0 pretrain on 2021–2023 classes not in 2024's 182 (first 5 s); step 1 15 epochs on 2024; step 2 full data; LR/optimizer not stated.
- Pseudo-labels / distillation: 1 round (best-CV step 1 model labels soundscapes); KD only explored.
- Inference: OpenVINO, ~90 min; logit ensemble of 3 (slightly better than rank).
- Reported effects: not stated numerically.
- Did not work / untested: SED variants, 1D models, other mixups (Sumix best), longer durations, heavy augs, multi-round PL, TTA, KD; pseudo labels looked "inaccurate" when visualized.

#### 9th, Aphysict (Kaggle writeup 511510)
- Front end: not stated.
- Model: eca_nfnet_l0 (×2 different splits / SupCon weights), tf_efficientnetv2_b0, rexnet_100.
- Head: 2023 model plus bottleneck `Linear → BatchNorm1d → ReLU`, bottleneck_dim 1024 ("actually 512 is better").
- Labels: not stated.
- Loss: BCE + weight·SupCon on domain labels (train 0, soundscapes 1), the CAD bottleneck.
- Augmentation: cutmix and mixup only (time/freq mask on one model, which overfit).
- Training: no CV; tuned on public LB.
- Pseudo-labels / distillation: none; KD on train data did not work.
- Inference: neighbour-window averaging; runtime not stated.
- Reported effects: bottleneck < 0.01; baseline 0.65 public; SupCon weight 1e-4 best (0.68 / 0.66), 1e-2 gives 0.56 / 0.57; temperature 0.10 best (0.68 / 0.66); post-process +0.01–0.02; v2_b0 0.65 / 0.62; rexnet_100 0.63 / 0.64; unselected nfnet pair 0.68 private.
- Did not work: pretrain on 22/23, KD, Entmin, DANN, focal with CAD.

#### 10th, Tamo (Kaggle writeup 511596)
- Front end: single-channel spectrogram; params not stated.
- Model: tf_efficientnetv2_b0, b3 (timm).
- Head / loss: not stated.
- Labels: soft pseudo labels; per class, values below the top 90% set to 0; train labels and pseudo labels combined.
- Augmentation: SNR mixing of unlabeled (tgt) and labeled (add) waves, random db up to ~50, p=0.5.
- Training: three stages: 2021–2024 → 2024 or 2021–2024 → + unlabeled data; schedule not stated.
- Pseudo-labels: 1 round; 4 min files split into 48 segments; top 10% lowest-entropy segments used.
- Inference: not stated.
- Reported effects: pseudo-label method ~+0.04 LB.
- Did not work: not stated.

#### 11th, BestOverfitting (Kaggle writeup 511499)
- Front end: 32 kHz, n_mels 128, fmin 20, fmax 16000, n_fft 2048, hop 512; secondary_coef 1.0.
- Model: 2023 4th-place model with efficientnet b0/b1/b2.
- Head: not stated (2023 4th-place architecture).
- Labels: secondary labels 1.0.
- Loss: not stated.
- Augmentation: HorizontalFlip p=0.5; OneOf(Cutout 5×16, CoarseDropout 4 holes) p=0.5; MixupV2 with mix range (0.3, 0.7) and label union.
- Training: pretrain first 15 s of 2021–2023 (2024 classes removed), then first 5 s of 2024; plus ff1010bird nocall.
- Pseudo-labels / distillation: pseudo labels did not work; HuBERT distill and BirdNET distill/finetune did not work.
- Inference: ONNX (notebook name "lhw-final-en6-onnx"); 6-model ensemble; post-processing "slightly" helps.
- Reported effects: single b2 0.68 public / 0.67 private; 6-model 0.7 / 0.67 without post-processing; extra mp3 dropped LB.
- Did not work: HuBERT, BirdNET distill, pseudo labels, model-scored segment selection, heavy aug.

#### 15th, InnerVoice (Kaggle writeup 511559)
- Front end: not stated (salmanahmedtamu baseline).
- Model: eca_nfnet_l0 and effnet_b0.
- Head / loss: not stated (baseline).
- Labels: pseudo labels for ~21k selected frames.
- Augmentation: baseline augs; noise from nocall + ESC-50.
- Training: phase 1 pretrain on BirdSet XCM + BirdCLEF 2021–2023, then 2024; phase 3 pretrain and train with noise.
- Pseudo-labels: uncertainty-driven self-training: eval-mode labels vs 8 dropout-noisy train-mode seeds; keep frames with cosine distance < mean − std.
- Inference: PyTorch script, limited to 2 models; no OpenVINO.
- Reported effects: phase 1 0.66 / 0.63; final 2-model 0.702 / 0.666.
- Did not work: not stated; regrets not using OpenVINO.

#### 18th, Moyashii (Kaggle writeup 511851)
- Front end: varied spectrogram settings, values not stated.
- Model: teachers ECA NFNet L0/L1; students EfficientNet B0/B1.
- Head: not stated.
- Labels: not stated.
- Loss: focal + L_MLD (KL on p and 1−p, warmup by epoch).
- Augmentation: varied, not stated.
- Training: not stated.
- Distillation: logit KD vs DKD vs MLD.
- Inference: OpenVINO (appendix converts ScaledStdConv2d to Conv2d for nfnet); 4 distilled students.
- Reported effects: pattern 1 student 0.681507 / 0.638541, KD 0.674996 / 0.639671, DKD 0.657009 / 0.629826, MLD 0.695467 / 0.655356; pattern 2 MLD 0.704317 / 0.633722; pattern 3 MLD 0.693386 / 0.667936.
- Did not work: logit KD, DKD.

#### 25th (self-reported), aadityaporwal (discussion 511564)
- Ensemble of public notebooks by aikhmelnytskyy, tc0000, salmanahmedtamu, shadesh; started 10 days before deadline. All other fields not stated. CEUR note by the same author (Porwal, paper-204): EfficientNet-B0 on 2024 data with heavy augs + EfficientNet-B1 pretrained on previous years, 0.653 private / 0.663 public (overview summary; PDF not read).

#### 27th (self-reported), discussion 511793
- Generic EfficientNet explainer; mel spectrograms at 32 kHz; references the awsaf49 KerasCV starter notebooks. All other fields not stated; "The final outcome from the model is very sensitive to hyper-parameter settings."

#### 31st, Sietse Schröder (Kaggle writeup 511567)
- Equal-weight average of two public notebooks (tc0000 starter, LB .654; aikhmelnytskyy pretraining infer, LB .632); post-processing 75% file average + 25% row; ~1 h runtime. All other fields not stated.

#### 247th, Team Epoch (Kaggle topic 523375 + CEUR paper-211, fetched)
- Front end: 32 kHz; mel 256×256, 1 Hz to 16 kHz, normalized to 0–1; frequency-based noise filter and test-time audio rescaling for shift mitigation.
- Model: convnext_tiny (0.701 public, unstable) and eca_nfnet_l0 (0.688 public, stable), timm.
- Head: sigmoid outputs; not otherwise stated.
- Labels: not stated; two-stage call/no-call model trained on freefield1010 (stage one 0.810, metric as written).
- Loss: BCE.
- Augmentation: 1D phase shift p=0.5 shift_limit 0.5, amplitude shift p=0.5, MixUp p=0.5, CutMix p=0.5; 2D CutMix p=0.5.
- Training: 50 epochs, lr 1e-4, AdamW, single-cycle cosine with 2 warmup epochs; RTX A5000.
- Pseudo-labels / distillation: none described in the note (the CLEF overview's summary mentions pseudo-labeling; not found in the note text, UNVERIFIED).
- Inference: ONNX and OpenVINO "~2×" speed-up; multiply each prediction by the soundscape mean over 48 windows.
- Reported effects: soundscape-mean post-processing "~0.02 on public and private"; MixUp1D "~0.03" on the leaderboard; ablation public/private correlation 0.85; local ~0.995 AUROC but public dropped above ~0.98 local.
- Did not work: CutMix (cuts out calls), PhaseShift (too extreme), DANN/MDD, two-stage no-call pipeline, pretraining on more previous-year data.

### Cross-cutting notes for drafters

- Pseudo-labelling the new `unlabeled_soundscapes` was the dominant lever: ranks 1, 2, 3, 6, 7, 8, 10 used it (also 15th). The top two non-users were 4 and 5, who instead added raw-waveform models (overview and their writeups).
- Pseudo-labelling doubled as distillation from slow teachers: 3rd (big level-0 ensembles incl. AVES into EfficientViT-B0), 1st (Google classifier + own models), 7th (BirdNET + Google classifier mining, plus explicit KD), 2nd (ensemble labels iterated 3 rounds). 18th used an explicit multi-label KD loss.
- Google bird-vocalization classifier (Perch) / BirdNET used as data filters or labellers, not as submitted models: 1st (filter + 0.05 pseudo labels), 7th (BirdNET extraction, niwpig1 via Google classifier), 8th (foreground filter). BirdNET embeddings as features failed for 4th and 7th.
- Small fast backbones won under the 2 h CPU cap: EfficientNet-B0 at 1st, 2nd, 4th (raw), 5th, 8th; EfficientViT-B0 at 3rd; RegNetY-008 at 1st. 1st found SED and the 2021 2nd-place CNN head "slower" and worse than "pure backbones"; 7th and 8th still used SED.
- Export: OpenVINO at 1st, 4th (INT8), 5th, 7th (INT8 SED), 8th; 3rd chose ONNX after seeing about 0.01 drop with OpenVINO.
- Temporal post-processing appears almost everywhere: neighbour smoothing at 2nd, 3rd, 4th, 6th, 9th; 1st uses 10 s centred windows plus chunk averaging; soundscape-level boosts at 3rd (max-based, unreliable on private), 4th (cut-off), 6th (0.2 global mean).
- No reliable CV: 3rd, 4th, 6th, 8th, 9th say so explicitly (9th: "No CV, only public leaderboard"); 4th built a synthetic soundscape validation set. Several teams left better private runs unselected (1st 0.691749, 2nd stage 3 0.69527, 3rd single models > 0.70, 7th 3-subset 0.690440).
- Extra Xeno-canto data was mixed: 1st and 11th found it hurt; 3rd used it capped at 500 per species; 2nd used it in one of six models.

### UNVERIFIED items in this section: 5

- 25th rank of topic 511564 (aadityaporwal) is self-reported in the topic title; not matched to the leaderboard file.
- 27th rank of topic 511793 is self-reported ("silver medal with 27th rank"); team not identified.
- Kumar et al. working note (overview reference [19]): not present in the fetched Vol-3740 index, so no URL.
- Private ranks of DS@GT, Dmitriev, and TUC Media Computing working-note teams are not stated in any fetched source.
- Team Epoch pseudo-labelling: the CLEF overview says their best models used pseudo-labeling, but the fetched working note (paper-211) text does not describe any.

