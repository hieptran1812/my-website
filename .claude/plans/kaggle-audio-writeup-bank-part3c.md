# Kaggle Audio & Speech: Writeup Bank, Part 3c (BirdCLEF+ 2025)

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

## BirdCLEF+ 2025 (`birdclef-2025`)

### Facts

| Field | Value |
| --- | --- |
| Host | Cornell Lab of Ornithology (API); co-organised by Chemnitz University of Technology, Fundación Biodiversa Colombia, Google Research, iNaturalist, Instituto Humboldt, K. Lisa Yang Center (Cornell), LifeCLEF, Red Ecoacústica Colombiana, UCL, Xeno-canto (Overview page) |
| Dates | Start 2025-03-10; entry and team-merger deadline 2025-05-29; final submission 2025-06-05, 23:59 UTC (Timeline page; API deadline 2025-06-05T23:59:00Z) |
| Teams / competitors / submissions | 2,031 teams, 2,575 competitors, 71,548 submissions (API, after leaderboard cleaning). Host recap topic: "9,829 registrations and 2,757 participants on 2,161 teams", "76,381 submissions from 86 countries". CLEF overview paper Section 4: 2,025 teams, "nearly 2,569 competitors", 70,674 runs. The three sources disagree; use the API figures for the cleaned leaderboard. |
| Prizes | USD 50,000 total: 1st $15,000, 2nd $10,000, 3rd $8,000, 4th $7,000, 5th $5,000 (Prizes page). Plus best working note award: two winners, $2,500 each (Prizes page) |
| Metric | "a version of macro-averaged ROC-AUC that skips classes which have no true positive labels" (Evaluation page); API name "Birdclef ROC AUC". One row per 5-second window, one probability column per species (206 columns). Classes with no positive in the scored split are dropped from the macro average, so predicting species absent from test costs nothing. No thresholding; only within-class ranking across rows matters. Padding/ties: not stated on the Evaluation page. |
| Taxa | 206 species columns: birds (eBird codes), amphibians, mammals, insects (iNaturalist taxon IDs) (data page). Insecta includes family-level labels (Cicadidae, Gryllidae, Tettigoniidae) per the 1st place writeup. |
| Train data | `train_audio/`: short focal recordings from xeno-canto (XC), iNaturalist, and the Colombian Sound Archive (CSA) of the Humboldt Institute, resampled to 32 kHz `ogg` (data page). Overview paper: "more than 38,000 labeled training recordings covering 206 species". Metadata includes secondary labels, rating (XC only), lat/long, author, collection. |
| Unlabeled data | `train_soundscapes/`: unlabeled 1-minute soundscapes from the same reserve; "precise recording sites of unlabeled soundscapes do NOT overlap with recording sites of the hidden test data" (data page). Overview paper: 11,340 unlabeled soundscapes released (63 sites, 180 files per site) in the ESMT dataset. |
| Test data | "approximately 700 recordings", 1 minute each, 32 kHz (data page); overview paper says 705 one-minute soundscapes. Recorded with AudioMoth at El Silencio Natural Reserve, Middle Magdalena Valley, Colombia. "Not all species from the train data actually occur in the test data." |
| Inference limit | CPU notebook <= 90 minutes; GPU submissions disabled (1 minute GPU runtime); internet disabled; freely and publicly available external data and pretrained models allowed (Code Requirements page; API maxCpuRuntimeMinutes 90, maxGpuRuntimeMinutes 1) |
| Public / private split | API leaderboardPercentage 34, i.e. about 34% public / 66% private. Overview paper: "two-thirds of the test data was allocated to the private leaderboard and one-third to the public leaderboard", split randomly. |
| Limits | Max team size 5, 5 submissions per day (API) |

### Final private leaderboard, top 10

| Rank | Team | Private | Public rank (score) | Writeup |
| --- | --- | --- | --- | --- |
| 1 | Nikita Babych | 0.93067 | 1 (0.93376) | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n) |
| 2 | volodymyr vialactea | 0.92893 | 6 (0.92553) | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab) |
| 3 | Leon&Simon | 0.92801 | 5 (0.92660) | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/leon-simon-3rd-place-solution) |
| 4 | Dylan Liu | 0.92449 | 11 (0.92239) | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/dylan-liu-4th-place-solution) |
| 5 | Noir | 0.92427 | 2 (0.92970) | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/noir-5th-place-solution-self-distillation-is-all-y) |
| 6 | Takoi | 0.92353 | 3 (0.92901) | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/takoi-6th-place-solution) |
| 7 | yokuyama & RihanPiggy | 0.92278 | 7 (0.92463) | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/yokuyama-rihanpiggy-7th-place-solution) |
| 8 | Starry | 0.92242 | 8 (0.92433) | no attached writeup; discussion post [583324](https://www.kaggle.com/competitions/birdclef-2025/discussion/583324) by member shtljw |
| 9 | finally not overfitting | 0.92163 | 18 (0.91392) | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/finally-not-overfitting-9th-place-solution) |
| 10 | lhwcv | 0.92137 | 16 (0.91597) | [writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/lhwcv-10th-solution) |

- Small shake-up at the top: the public #1 stayed #1 (0.93376 public to 0.93067 private), and 7 of the public top 10 stayed in the private top 10. The top 10 private scores span 0.93067 to 0.92137, a 0.0093 gap (the overview paper's "differing by only 0.9%").
- Risers into the top 10: Dylan Liu public 11 to private 4 (+7), finally not overfitting public 18 to private 9 (+9), lhwcv public 16 to private 10 (+6). Dylan Liu credits the climb to his soft AUC loss ("my improvement from 11th to 4th on private lb is probably due to the use of this loss"). Within the top 10, volodymyr vialactea rose 6 to 2 (+4).
- Fallers out of the top 10: Hicham Bellafkir public 4 (0.92774) to private 17 (0.91503), Wonder of U public 9 to private 15, Konstantin Dmitriev public 10 to private 35 (0.90458). Noir (public 2 to private 5) and Takoi (public 3 to private 6) fell 3 places but stayed in the money zone or top 10.

### All published writeups (23 writeups found)

19 Kaggle posts (18 attached writeups plus the 8th place discussion post; the facts index lists the 29th place post twice) and 4 CEUR-WS Vol-4038 team working notes: one by the 2nd place team (paper_256, listed in its row) and 3 not tied to a Kaggle writeup.

| Private rank | Team | Title / URL | One-line key idea |
| --- | --- | --- | --- |
| 1 | Nikita Babych | [1st Place Solution: Multi-Iterative Noisy Student Is All You Need](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n) | 20 s SED, 4 rounds of noisy-student self-training via 0.5/0.5 MixUp of every train clip with a pseudo-labelled soundscape, power-transformed pseudo-labels, separate Amphibia/Insecta model on extra XC species |
| 2 | volodymyr vialactea | [2nd Place. Journey Down the Rabbit Hole of Pseudo Labels](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab); paper [CEUR-WS Vol-4038 paper_256](https://ceur-ws.org/Vol-4038/paper_256.pdf); [GitHub](https://github.com/VSydorskyy/BirdCLEF_2025_2nd_place) | Backbones pretrained on a massive XC set (2024 checkpoints), 2 to 3 pseudo-label iterations with confidence filter and low-prob trimming, per-file max-probability postprocessing |
| 3 | Leon&Simon | [3rd Place Solution](https://www.kaggle.com/competitions/birdclef-2025/writeups/leon-simon-3rd-place-solution) | CNN + SED on 5 backbones, extra 102 BirdCLEF 2023 classes for a validation split, XC/iNat extra data, pseudo-labelled soundscapes, ONNX ensemble |
| 4 | Dylan Liu | [4th place solution](https://www.kaggle.com/competitions/birdclef-2025/writeups/dylan-liu-4th-place-solution); [GitHub](https://github.com/dylanliu2/BirdCLEF2025-4th-place-solution) | Soft pairwise AUC loss that accepts soft labels, plus semi-supervised learning; 16 EfficientNet-family models |
| 5 | Noir | [5th place solution: Self-Distillation is All You Need](https://www.kaggle.com/competitions/birdclef-2025/writeups/noir-5th-place-solution-self-distillation-is-all-y); [GitHub](https://github.com/myso1987/BirdCLEF-2025-5th-place-solution) | Iterative self-distillation (re-initialised students) on train_audio, then on train_audio + soundscapes 1:1; voice removal via Silero VAD + manual listening |
| 6 | Takoi | [6th place solution](https://www.kaggle.com/competitions/birdclef-2025/writeups/takoi-6th-place-solution) | SED with BCEWithLogits applied to both (sigmoided) clipwise output and max segment logits; pseudo-labels from max segment logits |
| 7 | yokuyama & RihanPiggy | [7th place solution](https://www.kaggle.com/competitions/birdclef-2025/writeups/yokuyama-rihanpiggy-7th-place-solution) | Blend of expert SED/CNN models on species subsets, 4 pseudo-label iterations, BirdNET-extracted soundscape clips, min-max logit ensembling, soundscape max postprocessing |
| 8 | Starry | [8th place solution (discussion)](https://www.kaggle.com/competitions/birdclef-2025/discussion/583324) | Pseudo-labels + MLD knowledge distillation + FilterAugment + online pseudo-labels; 2 SED + 1 CNN |
| 9 | finally not overfitting | [9th place solution](https://www.kaggle.com/competitions/birdclef-2025/writeups/finally-not-overfitting-9th-place-solution) | SED (2023 2nd place code) with RMS sampling, top-10% soft pseudo-labels, ONNX; an ONNX multi-thread timeout cost a better ensemble |
| 10 | lhwcv | [10th Solution](https://www.kaggle.com/competitions/birdclef-2025/writeups/lhwcv-10th-solution) | SED + CE loss with a negative-logit penalty, iterative two-threshold clean pseudo-labels, ConvNeXt Tiny + EfficientNetV2-S, 10-model ensemble |
| 11 | Baiph | [11th solution](https://www.kaggle.com/competitions/birdclef-2025/writeups/baiph-11th-solution) | 206 classes expanded to 316 with past-competition data; CE loss over BCE (0.83 to 0.88); entropy-screened pseudo-labels |
| 12 | 223223223 | [12th place solution](https://www.kaggle.com/competitions/birdclef-2025/writeups/223223223-12th-place-solution) | 12 SED models with frequency-axis attention (2023 3rd place style), checkpoint soups of epochs 30 to 50, EMA, OpenVINO |
| 13 | H&K&Z | [13rd solution for BirdCLEF+ 2025](https://www.kaggle.com/competitions/birdclef-2025/writeups/h-k-z-13rd-solution-for-birdclef-2025) | 2023 2nd place SED code with v2s, human-voice removal, Sumix instead of mixup (+0.01), staged pseudo-labelling |
| 14 | Kelvin & Yevhenii | [14th place solution](https://www.kaggle.com/competitions/birdclef-2025/writeups/kelvin-yevhenii-14th-place-solution) | Only tf_efficientnetv2_m.in21k SED; rounds of distillation mixing full-audio (0.3) and 10 s chunk (0.7) pseudo-labels |
| 26 | Salman Ahmed | [Public 20th / Private 26th Solution](https://www.kaggle.com/competitions/birdclef-2025/writeups/salman-ahmed-public-20th-private-26th-solution-lb-) | Very high mel resolution (384 to 448 mels), 15 s RMS-sampled chunk split into 3 x 5 s with max over segments; author of public notebooks credited by 3rd place |
| 28 | We are birds | [28th Place Solution: SED with Segment-Based Voice Removal & Progressive Pseudo-Label Training](https://www.kaggle.com/competitions/birdclef-2025/writeups/we-are-birds-28th-place-solution-sed-with-segment-) | 5-backbone SED, segment-based voice removal, progressive (dynamic probability) pseudo-label mixup, batch 128 |
| 29 | Toads & Locust | [29th Place Solution](https://www.kaggle.com/competitions/birdclef-2025/writeups/toads-locust-29th-place-solution-for-the-birdclef-) | EfficientNet-B3 / ResNeSt-50 / NFNet-l0, multi-class focal loss, 10 to 30 s training segments |
| 38 | Hatol | [Place 38, 0.902 AUC score](https://www.kaggle.com/competitions/birdclef-2025/writeups/hatol-place-38-0-902-auc-score) | EfficientNet-B0 CNNs blended with public SED kernels via a Quantile-Mix ensemble |
| 147 | C R Suthikshn Kumar | [BirdCLEF+ 2025: Bronze Medal Solution](https://www.kaggle.com/competitions/birdclef-2025/writeups/c-r-suthikshn-kumar-birdclef-2025-bronze-medal-sol) | Blend of two public-notebook models (eca_nfnet_l0 and seresnext26t_32x4d) |
| not stated (team DS@GT) | Miyaguchi, Gustineli, Cheung (DS@GT) | [Distilling Spectrograms into Tokens: Fast and Lightweight Bioacoustic Classification for BirdCLEF+ 2025](https://ceur-ws.org/Vol-4038/paper_249.pdf) | MFCC to 256 k-means tokens, Word2Vec embeddings, linear head (paper); also BirdNET/Perch(TFLite)/BirdSet model-zoo baselines, best BirdSetEfficientNetB1 0.810 public / 0.778 private; STSG 0.559 / 0.520 in ~6 min CPU (best working note award) |
| not stated (team echo, 0.568 public / 0.561 private) | Gokulnath, Das, Gaikwad, Senthilnathan, Sawant | [One Detector per Bird: A Scalable Binary Classification Approach for BirdCLEF 2025](https://ceur-ws.org/Vol-4038/paper_254.pdf) | 206 independent XGBoost binary detectors on binary frequency-activation and log-mel statistic features, targeted augmentation for zero-F1 species |
| 1455 (self-reported, team Hathaway Tan; 0.751 public / 0.771 private) | Tan, Wang | [Dual-branch Network for Species Identification via Passive Acoustic Monitoring](https://ceur-ws.org/Vol-4038/paper_259.pdf) | Mel branch (ConvNeXt-v2, random init) + MFCC branch (ResNet50, ImageNet) with late fusion |

Kaggle ranks: Tan & Wang self-report 1455th; DS@GT and team echo give no rank (**UNVERIFIED**).

Host topics (not solutions): [BirdCLEF+ Working Notes, Winners announcement (567628)](https://www.kaggle.com/competitions/birdclef-2025/discussion/567628) by stefankahl; [Recap of Competition, Congratulations to the Winners! (583445)](https://www.kaggle.com/competitions/birdclef-2025/discussion/583445) by elizabethpark (Kaggle Team). Summarised below.

### Decision logs, ranks 1 to 3

#### 1st: Nikita Babych (solo)

URL: https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n (discussion 583577).

Summary: SED models (SED head adapted from the 2021 4th place, GeM frequency pooling, 3-channel repeated mel input) on 20-second chunks (mel 224 bins, n_fft 4096, hop 1252, image 3x224x512, fmax 16 kHz, absmax normalised audio). Stage 1 is supervised (CE loss, 15 epochs, AdamW 5e-4 to 1e-6, cosine warm restarts every 5 epochs, mixup p=0.5, batch 64; EfficientNet-B0 and RegNetY-008). Then four rounds of "Multi-Iterative Noisy Student" self-training: every labelled training clip is mixed 0.5/0.5 on raw audio with a random 20 s pseudo-labelled soundscape window, sampled by a WeightedRandomSampler weighted by the soundscape's sum of max label probabilities, with drop_path 0.15 and 25 to 35 epochs; pseudo-labels are raised to a power > 1 between iterations to suppress noise. Backbones grow per iteration (B0/RegNetY-008, then B3/RegNetY-016, then B4/eca_nfnet_l0). A dedicated EfficientNet-B0 trained on 700 Amphibia/Insecta species (train + 17,197 extra XC clips) adds its columns for target species. Inference averages overlapping framewise SED outputs from neighbouring chunks, smooths with [0.1, 0.2, 0.4, 0.2, 0.1], uses delta-shift TTA, runs OpenVINO without quantisation, computes spectrograms once for all models. Final: 7 models from different iterations. Validation was public LB only.

| # | Observation | Hypothesis | Experiment | Evidence (CV / public / private) | Decision | Quote |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Amphibia and Insecta calls are long and repetitive | Longer inputs help these groups | Chunk sweep with 5-fold SED EfficientNet-B0, hop scaled with length | Public: 5 s 0.842, 10 s 0.864, 15 s 0.87, 20 s 0.872, 30 s 0.872 | 20 s chunks (30 s no better, slower) | "the long duration and repetitiveness of their calls are distinctive features for species from these groups" |
| 2 | No CV/LB correlation; single-model LB varies a lot by seed | Host said public/private distributions are similar | Validate on public LB only, with 2 to 5 fold ensembles per idea | Final public 0.93376 to private 0.93067 (API), so public tracked private | Public LB as the only validator | "I validated ideas using only the public LB" |
| 3 | Loss choice debated in forum | CE handles imbalance better than BCE/focal | CE vs BCE/Focal with tuned LR and epochs | "similar results"; CE "a bit better" (no numbers) | CE, labels not normalised to sum 1 | "CE gave me a bit better results, so I settled on it" |
| 4 | Supervised approach hit a ceiling; concatenating pseudo-labelled data in batches failed | Unlabelled soundscapes needed, but via noise | MixUp of raw train audio with pseudo-labelled soundscape audio; Beta weights too low failed, constant 0.5 worked | Not given numerically for the Beta vs constant step | Constant 0.5 blend | "after switching to a constant blending weight of 0.5(Beta's parameters = inf), the magic started to happen" |
| 5 | Ratio of mixed samples per batch matters | More mixing is more noisy-student signal | Ratio sweep in 0.25 steps, 5-fold B0 | Public: 0 = 0.872, 0.25 = 0.883, 0.5 = 0.887, 0.75 = 0.89, 1.0 = 0.898 | Mix every train sample | "mixing every training sample with a random pseudo-labeled sample showed the best score" |
| 6 | Noisy Student paper uses Stochastic Depth | Model noise helps self-training | drop_path_rate 0.15 in self-training vs supervised | Up to +0.005 public in self-training; no gain in supervised | drop_path 0.15 for all self-trained models | "Applying Stochastic Depth during supervised training didn't lead to any improvement" |
| 7 | Low-sum soundscapes are pseudo-labelled poorly | Weight sampling by label confidence | WeightedRandomSampler with weight = sum of max label probabilities | "stabilized training and boosted the LB score" (no number) | Keep sampler | "samples with more accurate pseudo-labels were sampled more frequently" |
| 8 | Re-pseudo-labelling with self-trained models made later iterations fail to converge | Pseudo-labels too noisy; logit temperature inflates values above 0.5 | Power > 1 on probabilities, tuned per iteration on LB | Public: it1 power 1 = 0.909; it2 1/0.65 = 0.918; it3 1/0.55 = 0.927; it4 1/0.6 = 0.93; 5th iteration no gain | Stop at 4 iterations | "only initially confident labels survive" |
| 9 | Amphibia/Insecta underrepresented; family-level insect labels behave like specific species | A model trained on many more species of these groups learns better features | Separate B0 on 700 species / 17,844 samples (train + XC under 60 s), batch 128, 40 epochs | +0.002 to 0.003 public; min 5 samples per species "dropped scores a lot" | Include in ensemble | "Tettigoniidae and Gryllidae target labels are related to the specific species" |
| 10 | Taking max only from the central 5 s wastes SED framewise output | Overlap averaging acts as TTA | Average overlapping framewise predictions across neighbouring chunks | +0.002 to 0.003 public, "Consistently" | Keep | "a 1D analogue of 2D sliding-window segmentation of large images" |
| 11 | Extra XC data for target species | More data helps | Added 5,489 XC target-species clips | "It usually worsened results" | Used in only one model (eca_nfnet_l0) | "only one model saw that data" |
| 12 | Risk of overfitting by stacking iterations | Multi-stage, multi-backbone ensemble resists shake-up | 7 models from stage 1, iterations 3 and 4, and the Amphibia/Insecta model; tweaked vs equal weights | Public best 0.933 to private 0.930; writeup says equal weights gave "the best private submission, with a score of 0.935" (**UNVERIFIED**: exceeds the API private top score 0.93067, likely a typo or unselected run) | Slightly higher weights for B3 and eca_nfnet_l0 in the chosen sub | "ensembling of multi-stage models, diverse backbone architectures, and the dedicated model to certain species groups were crucial" |

Links: inference notebook https://www.kaggle.com/code/nikitababich/birdclef2025-1st-place-inference ; extra XC dataset https://www.kaggle.com/datasets/nikitababich/birdclef2025-1st-place-extra-data ; papers cited: Noisy Student https://arxiv.org/abs/1911.04252 , Design Choices for Enhancing Noisy Student Self-Training (WACV 2024) https://openaccess.thecvf.com/content/WACV2024/papers/Radhakrishnan_Design_Choices_for_Enhancing_Noisy_Student_Self-Training_WACV_2024_paper.pdf , Stochastic Depth https://arxiv.org/abs/1603.09382 . Prior solutions reused: 2021 4th place SED head, 2023 2nd place delta-shift TTA, 2024 2nd place pseudo-label mixup. No working note found in CEUR-WS Vol-4038 for this team.

#### 2nd: volodymyr vialactea (Volodymyr Sydorskyi, Fernando Gonçalves / vialactea)

URL: https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab (discussion 583699).

Summary: Spec to 2D CNN on 5 s segments with tf_efficientnetv2_s and eca_nfnet_l0 (SED head in one pipeline, MLP head in vialactea's). 50 epochs, batch 64, half-cosine schedule, Focal + BCE, label smoothing 0.005; RAdam 1e-4 for nfnet, AdamW 1e-4 for effnetv2. Balanced, square-root, and upsampling class balancing. The first key ingredient is pretraining backbones on a massive XC download (about 7,400 to 7,800 species, excluding this year's species). The second is pseudo-labelling: predict train_soundscapes with the best ensemble, keep 5 s windows whose max probability > 0.5, keep soft labels but zero values < 0.1, and swap a sampled training clip for a soundscape clip with p=0.4 when its class appears. Iteration 2 pseudo-labels the soundscapes rejected in iteration 1; an OOF-fold variant produced a "crazy pseudo mix". Augmentations are the team's 2023 setup. Postprocessing multiplies each chunk by the file's top probability per class. Final: 3 experiments (each submitted as all 5 fold models), no TTA. Additional XC data: 7,376 XC + 90 previous-competition clips.

| # | Observation | Hypothesis | Experiment | Evidence (CV / public / private) | Decision | Quote |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Last year's XC-pretrained backbones fine-tuned well | Large-scale in-domain pretraining helps the small 2025 set | Pretrain on XC excluding 2025 species, filter undersampled species, keep backbone only; pretraining on past competition data alone was also tried | Public 0.83 to 0.84 baseline to 0.86 to 0.87; past-competition-only pretraining "made things worse" | Use 2024 XC pretrains; one 2025 nfnet pretrain kept | "confirmed it was a killer feature" |
| 2 | Recordings often start and stop with the vocalisation; rare species have as few as 2 files | Training only on vocal sections avoids false positives | Compared random 5 s, first 7 s, first-or-last 7 s, and skipping non-vocal periods (manual inspection) | First-or-last 7 s best initially; skipping non-vocal 5 s windows "actually reduced LB" | Use whole audio, cut only "alien speech" (manual or automatic) | "Skipping random 5s periods in which there is no vocalization actually reduced LB" |
| 3 | Need a validator | Stratify by primary_label, group by author; handle rare species | Three fold strategies (rare samples in every val fold, same but removed from train, rare species only in train) | After public > 0.9, CV/public correlation "nearly absent" within ~1% AUC | Mostly strategies 1 and 3; checkpoints chosen by best val ROC AUC | "when we broke the 0.9 Public milestone, the correlation decided to take a rest" |
| 4 | Unlabelled soundscapes available | Soft pseudo-labels act as ensemble distillation plus domain adaptation | Iteration 1: keep windows with max prob > 0.5, zero probs < 0.1, swap in pseudo sample with p=0.4 when class matches; 4,430 files | Public 0.86 to 0.87 to 0.89 to 0.895 | Adopt | "Trim low probabilities to zero [...] This is a key step for removing noisy, unconfident labels" |
| 5 | Only the first iteration helped as designed | More iterations on unused soundscapes | Iteration 2 on rejected soundscapes (1,483 files); iteration 3 (1,437 files) no gain; OOF fold pseudo-labelling mixed with earlier labels | Public 0.90 to 0.91 after iteration 2; mixed-label effnetv2_s best solo 0.917 public / 0.91 private | Use the pseudo mix | "STACK MORE PSEUDO ITERATIONS!" |
| 6 | Strong per-file signal | Scale chunks by the file's top class probability to fix cross-file ranking | Multiply all 12 chunk predictions by the file max per class | +0.01 weaker models, about +0.005 stronger | Keep in final | "This consistently improved results" |
| 7 | 2024 4th place overlapping-window TTA | Overlap helps | TTA on best experiment | Public 0.917 to 0.922, private 0.91 to 0.918; did not work with postprocessing on public | Final without TTA (postprocessing chosen) | "it did not perform well with postprocessing on Public" |
| 8 | Turning off RandomFiltering/SpecAug | Easier augmentation fits better | Ablate augmentations | Slightly better CV, worse LB | Keep the full 2023 augmentation set | "don't make life easier for the model, robots should work!" (em dash replaced) |
| 9 | Fresh 2025 XC snapshot for pretraining | Newer pretrain better | Re-pretrain | "comparably or slightly worse than the 2024 pretrains" | One 2025 eca_nfnet_l0 checkpoint kept | not stated beyond this |

Failed: soft labels on main training data, latest-XC pretrain, extra iNat/XC data (for one member), Time Flip. Links: GitHub https://github.com/VSydorskyy/BirdCLEF_2025_2nd_place ; inference kernel https://www.kaggle.com/code/vladimirsydor/bird-clef-2025-ensemble-v2-final-final?scriptVersionId=244942051 ; short kernel https://www.kaggle.com/code/vladimirsydor/bird-clef-2025-minimul-inference?scriptVersionId=245080754 ; working note "Tackling Domain Shift in Bird Audio Classification via Transfer Learning and Semi-Supervised Distillation: A Case Study on BirdCLEF+ 2025" https://ceur-ws.org/Vol-4038/paper_256.pdf (one of the two $2,500 best working note winners per host topic 567628). Paper read in full: it confirms 15 models (3 experiments x 5 folds, chosen by Optuna on OOF AUC), adds full ablations (see technique blocks), and conflicts with the Kaggle writeup on label smoothing (0.05 vs 0.005) and NFNet LR (1e-3 vs 1e-4).

#### 3rd: Leon&Simon (leonshangguan, shanzhong8)

URL: https://www.kaggle.com/competitions/birdclef-2025/writeups/leon-simon-3rd-place-solution (discussion 583477).

Summary: Full 2025 data plus 102 extra classes from BirdCLEF 2023 (80% of BC2023 in train, 20% as validation), extra XC and iNaturalist data, CSA recordings cleaned of human voice with a public separation notebook plus manual filtering, and pseudo-labelled train_soundscapes from an ensemble. CNN and SED models on tf_efficientnet_b0_ns, tf_efficientnetv2_b3, tf_efficientnetv2_s.in21k_ft_in1k, mnasnet_100, spnasnet_100; two mel sets (128 or 96 mels, n_fft 2048, hop 512, 32 kHz, 0 to 16 kHz). Random sampling; cutmix, mixup, sumix plus human-voice background noise; Focal BCE; model soup over checkpoints; rank-aware power postprocessing from a public notebook; ONNX export. 20-model ensemble reached private 0.927, but the best LB came from "6 models each" without mnasnet and spnasnet.

| # | Observation | Hypothesis | Experiment | Evidence (CV / public / private) | Decision | Quote |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | CV and LB unstable | Extra classes give a usable held-out set | Train on 100% BC2025 + 80% BC2023 (102 classes), validate on 20% BC2023 | "much more consistent" than earlier attempts; no numbers | Keep as rough convergence check | "While the CV-LB correlation was still not perfectly stable, it was much more consistent" |
| 2 | CSA files contain human speech | Cleaning removes label noise | Public voice-separation notebook + manual filtering | not stated | Keep | not stated |
| 3 | Clip sampling choice | Random crop generalises better | Random vs fixed first 5 s vs RMS-based | "Random sampling outperformed" (no numbers) | Random sampling | "Random sampling outperformed fixed-first-5s and RMS-based approaches" |
| 4 | Robustness to speech in test | Speech as background noise helps | Added human-voice noise to augmentation | not stated | Keep | not stated |
| 5 | Ensemble size under 90 min CPU | More backbones help | 20 models (10 CNN + 10 SED) vs smaller set without mnasnet/spnasnet | 20 models: private 0.927; best LB with 6 models each (final private 0.92801 per API) | Smaller set | "our best lb is achieved by 6 models each, without mnasnet and spnasnet backbones" |
| 6 | Low-confidence predictions | Rank-aware power adjustment helps | Public "Post-processing with power adjustment" notebook | "helped adjust low-confidence predictions" (no number) | Keep; ONNX for speed | not stated |

Links: voice separation notebook https://www.kaggle.com/code/kdmitrie/bc25-separation-voice-from-data ; postprocessing notebook https://www.kaggle.com/code/myso1987/post-processing-with-power-adjustment-for-low-rank . No repo or working note found.

### Ranks 4 to 10 scorecards

| Rank / team | Backbone(s) | Front end | Head / pooling | Augmentation | Pseudo-labelling | Distillation | Export | Ensemble vs time | Did not work |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 Dylan Liu | efficientnet_lite0-4, efficientnet_b2-3, efficientnetv2_b2-3, efficientnetv2_s (labeler: 10 SED models b0-b4, v2_b0-b3, v2_s) | 3 mel parameter sets; "Smaller hop_length (64) and larger n_mels (256)"; first 10 s and random 10 s; sample rate not stated | SED (2023 2nd place inspired); soft pairwise AUC loss | Audio mixup with max of labels (for diversity) | Yes, labeler = 10 SED models on first 10 s; rounds not stated | Knowledge distillation "didn't help" | not stated | 16 models, 17 to 25 epochs, LR 5e-4 | Any pretraining, KD, non-EfficientNet models, normalisations other than 2D BN |
| 5 Noir | 4x tf_efficientnetv2_s, 3x tf_efficientnetv2_b3, 4x tf_efficient_b3_ns, 2x tf_efficient_b0_ns | 32 kHz, 192 mels, fmin 20, fmax 15000, window 2048, hop 768, log(mel+1e-6); random 10 s | SED; FocalLoss gamma 2; 10 epochs | Resample, Gain, FilterAugment, Freq/Time masking, Sumix on mel | Stage 3: train_soundscapes mixed 1:1 with train_audio, 2 more distillation rounds | Self-distillation 4 to 5 rounds on train_audio, re-init weights each round (Born-Again style, arXiv 1805.04770). Public (5-model ensembles) e.g. v2_s 0.839 to 0.884 (x5 distill) to 0.921 (stage 3 x2) | OpenVINO + ThreadPoolExecutor | 2 groups x 13 models; 2.5 s overlap TTA (alpha 0.5) raised public 0.919 to 0.928, private 0.917 to 0.924; smoothing [0.1, 0.8, 0.1] | CNN models, 1D models, too many augmentations; low-rank power postprocessing dropped for overfit risk |
| 6 Takoi | tf_efficientnet_b3.ns_jft_in1k, tf_efficientnetv2_b3.in21k (labelers also b5.ns_jft) | not stated | SED AttBlockV2, drop_path 0.2, dropout 0.5; BCEWithLogits on sigmoided clipwise output and on max segment logits ("technically inappropriate" but improved public) | not stated | Several rounds; round 1 from single-model clipwise, later rounds from ensemble max segment logits | not stated | not stated | 2 models final; public 0.928 / private 0.923 (writeup) | Clipwise outputs as pseudo-labels (values too small) |
| 7 yokuyama & RihanPiggy | SED tf_efficientnetv2_s_in21k, hgnetv2_b5/b3 expert models on species subsets (all, 146 aves, 70 major aves, 136 rare); CNN hgnetv2_b3 (5 s and 8 s, yokuyama) | 256 mels, n_fft 2048, 0 to 16 kHz, 10 s, image 384 (SED v2s); 192 to 256 mels, 50 to 14000 Hz for hgnet | SED attention; CNN GeM with learnable p + linear | AddBackgroundNoise, Gain, NoiseInjection, Gaussian/Pink noise, SpecAugment, SpecMixup; volume-normalised TTA | 4 iterations, 50% of each batch soundscape clips (2024 3rd place style); BirdNET-extracted clips (conf > 0.1) | Linear model merge of 3 checkpoints | OpenVINO async queue; SED quantised with NNCF | Min-max scaled logit blend + per-soundscape max postprocessing (~+0.01); public 0.924 / private 0.922 | 60 s SED, taxonomic aux losses, non-aves expert models, BirdNET/birdvocal KD, 2024 2nd place PL, pseudo-labels for the CNNs, CQT/PCEN front ends |
| 8 Starry (discussion only) | SED tf_efficientnetv2_b3, SED eca_nfnet_l0, CNN seresnext26t | 192 mels, "f_min/f_max: 40/140000" (sic), n_fft 2048, win 1024 / hop 512; train 10 s, infer 5 s; pretrained on 2021 to 2024 data | SED attention; CNN with mean over frequency then max over time | FilterAugment (linear + step), hard mixup (label = clamp(a+b)) | 10 s chunks, threshold 0.4; plus online pseudo-labels (clip + frame) | MLD knowledge distillation (2024), two-direction KD | not stated | 3 models, public 0.924 (single SED ~21 min); missed a 0.925 private sub | Low-rank power postprocessing on strong ensembles; KD on CNN |
| 9 finally not overfitting | SED efficientnetv2_b3, eca_nfnet_l0, seresnext26t (10 s); CNN efficientnet_b0 (5 s) | 32 kHz, 256 mels, 20 to 16000 Hz, n_fft 2048, img 384 (SED); 128 mels, hop 1024 (CNN); fmax minus 2000 at inference (+0.002) | SED (2023 2nd place code); FocalBCE; CNN CE then BCE | PitchShift, Shift, Sumix, Mixup2, time/freq masking, FilterAugment, PinkNoise; EMA; RMS sampling | 1 stage: top 10% classes as soft labels per 10 s chunk (+0.02 LB) | not stated | ONNX | 3 models chosen (public 0.913 / private 0.921); 4-model run timed out with ONNX multi-threads, 0.924 private after deadline single-thread | Raw signal model, rank average, energy-weighted RMS, common-name aux target, low-rank power PP, Gaussian noise |
| 10 lhwcv | ConvNeXt Tiny, EfficientNetV2-S | 384x160, 384x256, 320x192, 320x160 mels; 0 to 16 kHz; n_fft 1536/2048; train 10/15 s, infer 5 s | SED + CE loss plus 0.1 x penalty on negative logits above -5 | Additive mixup, freq/time masking, label smoothing, flip, optional noise | Iterative, two thresholds keep confident positives and negatives ("pp_data_clean") | not stated | not stated | 10 models, public 0.915 / private 0.921 (writeup); smoothing [0.02, 0.08, 0.8, 0.08, 0.02] + frequency-scaled mean blend | Plain CE on ConvNeXt gave many false positives |

### Organizer recap, CLEF working notes, and external sources

- Host topic 567628 (Stefan Kahl, "BirdCLEF+ Working Notes, Winners announcement"): announces the two $2,500 best working notes: "Tackling Domain Shift in Bird Audio Classification via Transfer Learning and Semi-Supervised Distillation: A Case Study on BirdCLEF+ 2025" (Volodymyr Sydorskyi, Fernando Gonçalves, i.e. the 2nd place team) and "Distilling Spectrograms into Tokens: Fast and Lightweight Bioacoustic Classification for BirdCLEF+ 2025" (Anthony Miyaguchi, Murilo Gustineli, Adrian Cheung). Notes were 4 to 8 pages, "independent of the final score"; timeline: working notes due June 18, 2025, camera-ready July 7, winners announced July 25. Proceedings in CEUR-WS.
- Host topic 583445 (Kaggle Team recap): 9,829 registrations, 2,757 participants, 2,161 teams, 76,381 submissions from 86 countries; 499 first-time competitors (17 in the top 100); leaderboard cleaned of rule violators (explains the gap to API counts of 2,031 teams).
- CLEF overview paper (fetched, full text read): Juan Sebastián Cañas, Stefan Kahl, Tom Denton, Maria Paula Toro-Gómez, Susana Rodriguez-Buritica, Jose Luis Benavides-Lopez, Juan Sebastián Ulloa, Paula Caycedo-Rosales, Holger Klinck, Hervé Goëau, Willem-Pier Vellinga, Robert Planqué, Alexis Joly. "Overview of BirdCLEF+ 2025: Multi-Taxonomic Sound Identification in the Middle Magdalena, Colombia", CLEF 2025 Working Notes, CEUR-WS Vol-4038 (confirmed), https://ceur-ws.org/Vol-4038/paper_232.pdf . Key content:
  - Releases the ESMT (El Silencio Multi-Taxonomic) dataset: 770 strongly labelled soundscapes (12.8 hours, about 15k bounding boxes, 4 taxa, dawn 5 to 7 AM and dusk 5 to 7 PM, 7 sites) plus 11,340 unlabeled soundscapes; AudioMoth v1.2.0, 1 minute every 5 minutes at 48 kHz, March and August 2023. Dataset: https://github.com/redecoacustica/elsilencio-dataset/
  - Species dropped from test labels when fewer than 5 training recordings or uncertain ID; renamed "BirdCLEF+" because of the non-bird taxa; 90-minute CPU limit chosen for real-world cost and "reducing the impact of ensembling".
  - Results: top private 0.930 (0.933 public), "top 10 systems differing by only 0.9%", top 25 above 0.905. Per-taxon mean ROC-AUC over top 25: Insecta 0.667 ± 0.113 (hardest, 3 classes), Amphibia 0.840 ± 0.145, Aves 0.936 ± 0.0809, Mammalia (Alouatta seniculus) 0.983 ± 0.020.
  - Write-up synthesis: SED "dominant", EfficientNet popular, RegNet and NFNet also; pseudo-labelling/self-training "proved key", with power scaling, low-confidence filtering, iterative refinement and confidence-weighted sampling; TTA via overlapping segments, smoothing, delta shifts; ONNX/OpenVINO/multiprocessing for runtime; separate Amphibia/Insecta models with external data; XC pretraining "significantly boosted early performance". It does not name individual Kaggle teams' ranks.
  - Four accepted working notes: Tan & Wang (paper_259), Gokulnath et al. (paper_254), Sydorskyi & Gonçalves (paper_256), Miyaguchi et al. (paper_249). All four were fetched and read; the overview's one-paragraph summary of Miyaguchi et al. (MFCC, 256 tokens, transformer student, under 5 minutes) does not match the paper (768-band mel, 16k tokens, Word2Vec + linear head, ~6 minutes).
- LifeCLEF 2025 umbrella overview: cited in the BirdCLEF paper as Picek, Kahl, Goëau, Adam et al., "Overview of LifeCLEF 2025: Challenges on species presence prediction and identification, and individual animal identification", Springer CLEF 2025 (LNCS). Not in Vol-4038; not fetched (**UNVERIFIED** beyond the citation).
- Team working notes in CEUR-WS Vol-4038 (https://ceur-ws.org/Vol-4038/): only the 2nd place team among the top 10 (paper_256). The other three notes come from low-ranked teams (best private 0.778, 0.561, 0.771); paper_254 misstates the winning score (claims 0.915 / 0.902).
- Repos from top 10: 2nd https://github.com/VSydorskyy/BirdCLEF_2025_2nd_place , 4th https://github.com/dylanliu2/BirdCLEF2025-4th-place-solution , 5th https://github.com/myso1987/BirdCLEF-2025-5th-place-solution (plus Kaggle model datasets and OpenVINO conversion/inference notebooks), 9th inference notebook https://www.kaggle.com/code/i2nfinit3y/bird2025-9th-place-solution?scriptVersionId=244060530 . Repos were not opened.

### Per-writeup technique blocks (all 23 writeups)

Sources: Kaggle bodies in `md/` (all read in full) and the four CEUR-WS Vol-4038 PDFs (paper_249, 254, 256, 259, fetched and read). "not stated" means absent from that source.

#### Rank 1: Nikita Babych (Kaggle writeup; evidence detail in the decision log)
- Front end: 32 kHz; 20 s chunks normalised by absmax; MelSpectrogram mel_bins 224, fmin 0, fmax 16000, n_fft 4096, hop 1252, top_db 80; 0 to 1 normalisation; image (3, 224, 512) from 3 repeated mel channels. No PCEN/CQT.
- Model / weights: stage 1 tf_efficientnet_b0.ns_jft_in1k, regnety_008.pycls_in1k; iteration 1 adds tf_efficientnet_b3.ns_jft_in1k, regnety_016.tv2_in1k; iterations 2 to 4 tf_efficientnet_b3/b4.ns_jft_in1k, regnety_016.tv2_in1k, eca_nfnet_l0.ra2_in1k; Amphibia/Insecta model tf_efficientnet_b0.ns_jft_in1k.
- Head / pooling: SED head adapted from the 2021 4th place; GeM frequency pooling.
- Label handling: all secondary labels = 1; labels not normalised to sum to 1; family-level insect labels kept (adding Tettigoniidae as a secondary label to its species worsened results); 5 folds with at least 1 sample per label per fold; Amphibia/Insecta model trained on 700 species with min 1 sample each, then only target-species columns inserted into a zero matrix.
- Loss: CrossEntropy (BCE/Focal "similar", CE "a bit better").
- Augmentations: mixup p=0.5 on raw audio with equal sampling weight per species, left zero-padding so mixed clips overlap; in self-training every clip mixed 0.5/0.5 with a pseudo-labelled 20 s soundscape window; random padding of short clips; Stochastic Depth drop_path_rate 0.15.
- Schedule: stage 1 15 epochs, LR 5e-4 to 1e-6, AdamW wd 1e-4, CosineAnnealingWarmRestarts restart every 5 epochs, batch 64; self-training 25 to 35 epochs; Amphibia/Insecta model 40 epochs, batch 128.
- Pseudo-labelling / distillation: 4 noisy-student iterations; pseudo-labels stored as 5 s max or framewise (4 frames per 5 s); WeightedRandomSampler weight = per-soundscape sum of max label probabilities; power on probabilities: it1 1, it2 1/0.65, it3 1/0.55, it4 1/0.6; 5th iteration failed.
- Inference: OpenVINO without quantisation; multiprocess loading; spectrograms computed once for all models; signal padded so first and last 5 s chunks are centred; overlapping framewise predictions from neighbouring 20 s chunks averaged; smoothing [0.1, 0.2, 0.4, 0.2, 0.1]; delta shift TTA (2023 2nd place); 7 models (1 B4 it3, 1 B3 it3, 2 RegNetY-016 it4, 1 eca_nfnet_l0 it3 with extra XC target data, 1 RegNetY-008 stage 1, 1 B0 Amphibia/Insecta); slight upweighting of B3 and eca_nfnet_l0; measured runtime not stated.
- Reported effects: chunk length public 5 s 0.842, 10 s 0.864, 15 s 0.87, 20 s 0.872, 30 s 0.872; mix ratio 0 0.872, 0.25 0.883, 0.5 0.887, 0.75 0.89, 1.0 0.898; iterations 0.909, 0.918, 0.927, 0.93; drop path up to +0.005; framewise overlap averaging +0.002 to 0.003; Amphibia/Insecta model +0.002 to 0.003; final public 0.933, private 0.930.
- Did not work: concatenating pseudo-labelled data in batches; low Beta mixup weights; Stochastic Depth in supervised training; extra XC target-species data (worsened, one model only); min 5 samples per species in the Amphibia/Insecta model; deeper models or ensembles for that model; 5th pseudo iteration. Author says 95% of 320+ logged ideas failed, list not published.

#### Rank 2: volodymyr vialactea (Kaggle writeup + CEUR-WS paper_256; evidence in the decision log)
- Front end (paper Table 11): 32 kHz, n_mels 128, f_min 20, n_fft 2048, hop 512, normalized; nnAudio on the fly; AmplitudeToDB top_db 80, amin 1e-10, then standardised and scaled to [0, 1]; random 5 s chunks; f_max not stated.
- Model / weights: tf_efficientnetv2_s and eca_nfnet_l0 (timm); ImageNet init replaced by in-domain pretraining on 819,032 XC + past BirdCLEF recordings over 7,489 species (2025 species removed, species with < 10 recordings dropped), best holdout checkpoint, head re-initialised.
- Head / pooling: SED-style head inspired by the attention head of [14] without RNN blocks (one member) or MLP (vialactea, Kaggle writeup); paper: 512 hidden channels, dropout 0.25 after encoder and 0.5 after hidden layer, ReLU, GeM pooling over frequency.
- Label handling: secondary labels at equal weight to primary; label smoothing alpha 0.05 (paper) vs "Label smoothing 0.005" (Kaggle writeup), a source conflict; class sampling weight (c_i / sum c_j)^gamma with gamma -0.5 baseline, gamma -1 (balanced) for EfficientNetV2, duplication of classes below 100 samples for NFNet; only "alien speech" removed.
- Loss: linear combination of BCE and Focal.
- Augmentations: MixUp on waveforms p=0.5 with element-wise max label (paper) / sum clipped to [0, 1] when mixing with pseudo samples; background mixing p=0.5 from soundscapes and ESC-50; SpecAugment; RandomFiltering (random EQ).
- Schedule: 50 epochs, batch 64; EfficientNetV2-S AdamW lr 1e-4, eps 1e-8, betas (0.9, 0.999); NFNet-L0 RAdam lr 1e-3 (paper) vs 1e-4 (Kaggle writeup), a source conflict; cosine to 1e-6, no warm-up; 5 folds stratified by primary label, grouped by author; checkpoint by best val ROC AUC; P100 5 folds 15 to 18 h, RTX 4090 5.2 to 5.7 h.
- Pseudo-labelling / distillation: teacher = 8 pretrained models averaged; keep 5 s chunks with max prob >= 0.5, zero probs < 0.1, soft targets; substitute a sampled clip with a pseudo sample of the same class with p=0.4; iteration 1 4,430 files / 19,405 chunks, iteration 2 1,483 / 3,750, iteration 3 1,437 / 4,108 (each on soundscapes not yet selected; 9,726 soundscapes used); OOF variant re-predicts all soundscapes per fold; full + OOF sets merged.
- Inference: FP16 OpenVINO; spectrogram computed once and reused; non-overlapping 5 s windows; TopN postprocessing with N=1 (multiply each chunk by the file's top class probability) applied at ensemble level; 15 models (3 experiments x 5 folds) chosen by Optuna on OOF AUC; no TTA in the final; measured runtime not stated.
- Reported effects (paper Table 5, public / private): baseline NFNet 0.847 / 0.868, EffV2-S 0.837 / 0.859; + transfer learning EffV2-S 0.881 / 0.889; Full I1 0.908 / 0.906; Full I2 0.910 / 0.909; OOF I2 + Full I2 0.917 / 0.910; Full I2 + PP 0.918 / 0.924; Full I3 + PP (NFNet) 0.917 / 0.924; best public ensemble 0.925 / 0.928, Optuna ensemble 0.921 / 0.929. Augmentation ablation (EffV2-S): without MixUp 0.835 / 0.835 vs enhanced baseline 0.835 / 0.871; without SpecAugment 0.845 / 0.861; without RandomFiltering 0.854 / 0.861. Extra data: train only 0.839 / 0.868, + 2 selected sources 0.835 / 0.871, + all sources 0.832 / 0.864. Kaggle writeup: overlap TTA 0.917 to 0.922 public, 0.91 to 0.918 private. Postprocessing +1 to 1.5% (paper).
- Did not work: past-competition-only pretraining; later XC / CSA / Kaggle-dataset pretraining variants; three metric-learning pretext tasks; removing non-vocal sections; manual curation and model-based relabelling; L2 rhythm model and convolution postprocessing beyond TopN; rank ensembling; soft labels on main training data; extra iNat/XC data; Time Flip.

#### Rank 3: Leon&Simon (Kaggle writeup; evidence in the decision log)
- Front end: two mel sets, 32 kHz, n_mels 128 or 96, f_min 0, f_max 16000, n_fft 2048, hop 512, normalized, center, constant pad, slaney norm, htk scale; clip length not stated.
- Model / weights: tf_efficientnet_b0_ns, tf_efficientnetv2_b3, tf_efficientnetv2_s.in21k_ft_in1k, mnasnet_100, spnasnet_100.
- Head / pooling: both CNN (clip) and SED models.
- Label handling: 102 extra BirdCLEF 2023 classes added (80% train, 20% validation); extra XC and iNat data; CSA cleaned of human voice with a public notebook plus manual filtering; secondary labels, smoothing, rating filter: not stated.
- Loss: Focal BCE.
- Augmentations: cutmix, mixup, sumix; human-voice noise as background; random clip sampling.
- Schedule: not stated (epochs, LR, optimizer, batch); model soup across checkpoints.
- Pseudo-labelling / distillation: train_soundscapes pseudo-labelled by an ensemble of the above models; rounds not stated.
- Inference: ONNX; rank-aware power adjustment for low-ranked classes (myso1987 public notebook); 20-model ensemble (5 backbones x 2 mel sets x CNN/SED) reached private 0.927; best LB from "6 models each" without mnasnet/spnasnet; runtime not stated.
- Reported effects: only the ensemble numbers above; final private 0.92801 (API).
- Did not work: fixed-first-5 s and RMS sampling (worse than random).

#### Rank 4: Dylan Liu (Kaggle writeup)
- Front end: "Smaller hop_length (64) and larger n_mels (256)"; 3 mel parameter types; first 10 s and random 10 s clips; sample rate, n_fft, fmin/fmax not stated.
- Model / weights: final 16 models of efficientnet_lite0 to lite4, efficientnet_b2/b3, efficientnetv2_b2/b3, efficientnetv2_s; pretrained weights source not stated.
- Head / pooling: SED (inspired by the 2023 2nd place).
- Label handling: not stated beyond soft labels from the labeler.
- Loss: SoftAUCLoss: pairwise log(1 + exp(-margin x (pos minus neg))) between predictions with label > 0.5 and < 0.5, weighted by (label minus 0.5) and (0.5 minus label); margin 1.0.
- Augmentations: audio mixup (sum of audios, max of labels) for some models.
- Schedule: 17 to 25 epochs, LR 5e-4; optimizer, batch, folds not stated.
- Pseudo-labelling / distillation: semi-supervised with a labeler of 10 SED models (efficientnet_b0 to b4, efficientnetv2_b0 to b3, efficientnetv2_s) trained on first 10 s; rounds not stated; knowledge distillation tried and failed.
- Inference: export, TTA, post-processing not stated; 16 models.
- Reported effects: SoftAUC + semi-supervised moved a single tf_efficientnetv2_b0 from 0.850 to 0.901 LB; CE models had "significantly better" CV but "significantly worse" LB than AUC-loss models; author credits private 11th to 4th to the loss.
- Did not work: any pretraining; knowledge distillation; non-EfficientNet models; normalisations other than 2D BatchNorm.
- Code: https://github.com/dylanliu2/BirdCLEF2025-4th-place-solution

#### Rank 5: Noir (Kaggle writeup)
- Front end: 32 kHz, mel_bins 192, fmin 20, fmax 15000, window 2048, hop 768, log(melspec + 1e-6); random 10 s segments.
- Model / weights: tf_efficientnetv2_s, tf_efficientnetv2_b3, tf_efficient_b3_ns, tf_efficient_b0_ns.
- Head / pooling: SED (Arai 2021 notebook style).
- Label handling: primary and secondary labels; Silero VAD to find voice files, manual removal of voice segments via a Streamlit tool; manual call-segment selection for classes with n < ~30; first 60 s of cleaned files, first 30 s otherwise; duplicate files in classes with < 20 samples; teacher predictions mixed with original labels to add missing secondary labels.
- Loss: FocalLoss gamma=2.
- Augmentations: Resample, Gain, FilterAugment, FrequencyMasking, TimeMasking, Sumix on mel.
- Schedule: Adam + cosine annealing with warmup; 10 epochs; stage 1 5 folds; stage 3 no folds, several seeds.
- Pseudo-labelling / distillation: stage 2 self-distillation on train_audio repeated 4 to 5 times, student re-initialised each round (Born-Again Networks, arXiv 1805.04770); stage 3 adds train_soundscapes 1:1 per batch with 2 more distillation rounds.
- Inference: OpenVINO + ThreadPoolExecutor; 2.5 s overlap with weighted combination, alpha 0.5 (2024 4th place style); smoothing [0.1, 0.8, 0.1]; 2 groups of 13 models (4 v2_s, 3 v2_b3, 4 b3_ns, 2 b0_ns, different seeds); runtime not stated.
- Reported effects (public, 5-model ensembles): v2_s 0.839 stage 1, 0.863 distill x2, 0.880 x4, 0.884 x5, 0.915 stage 3 x1, 0.921 x2; b0_ns 0.836, 0.871, 0.879, 0.883, 0.905, 0.912; v2_b3 0.842 to 0.918; b3_ns 0.921 stage 3 x2. Final group A: raw 0.919 / 0.917, + 2.5 s overlap 0.928 / 0.924, + smoothing 0.928 / 0.924 (public / private).
- Did not work: CNN-based models; 1D models; too many augmentations; their own low-rank power postprocessing (improved LB but dropped for overfit risk).
- Code: https://github.com/myso1987/BirdCLEF-2025-5th-place-solution

#### Rank 6: Takoi (Kaggle writeup)
- Front end: not stated.
- Model / weights: timm tf_efficientnet_b3.ns_jft_in1k, tf_efficientnetv2_b3.in21k (final); tf_efficientnet_b5.ns_jft_in1k also as labeler.
- Head / pooling: AttBlockV2 SED (softmax(tanh(att)) attention, sigmoid cla); drop_path_rate 0.2, drop_rate 0.5.
- Label handling: not stated.
- Loss: nn.BCEWithLogitsLoss on both clipwise_output (already sigmoided, "technically inappropriate" but improved public) and max over time of segment logits.
- Augmentations: not stated.
- Schedule: not stated.
- Pseudo-labelling / distillation: several rounds on train_soundscapes; round 1 from a single B3's clipwise output; later rounds from an ensemble's max segment logits (clipwise values too small to help).
- Inference: 2 models; export/TTA not stated.
- Reported effects: B3 without soundscapes using clipwise output public 0.900 / private 0.908; final public 0.928 / private 0.923.
- Did not work: clipwise outputs as pseudo-labels.

#### Rank 7: yokuyama & RihanPiggy (Kaggle writeup)
- Front end: RihanPiggy SED v2s: 10 s, n_mels 256, n_fft 2048, 0 to 16000 Hz, image 384; hgnetv2 models: 10 to 15 s, 192 to 256 mels, n_fft 2048, 50 to 14000 Hz, image 288; yokuyama CNN: n_mels 256, n_fft 2048, 50 to 14000 Hz, width 288, 5 s and 8 s chunks.
- Model / weights: SED tf_efficientnetv2_s_in21k (all species; 70 major aves); SED hgnetv2_b5.ssld_stage2_ft_in1k (146 aves; 136 rare species); CNN hgnetv2_b3.ssld_stage2_ft_in1k (70 major aves); yokuyama CNN hgnetv2_b3.ssld_stage1_in22k_in1k; plus raw-signal and simple CNN models for diversity.
- Head / pooling: SED attention; yokuyama CNN GeM with learnable p + linear (2021 2nd place style).
- Label handling: CSA human voice removed manually; extra XC downloads; time-series hand labels for some rare classes; species-subset expert models.
- Loss: yokuyama BCE; RihanPiggy rare model 0.25 x focal; others not stated.
- Augmentations: AddBackgroundNoise, Gain, NoiseInjection, GaussianNoiseSNR, PinkNoiseSNR, SpecAugment, SpecMixup (yokuyama).
- Schedule: yokuyama AdamW max_lr 1e-3, wd 1e-3, linear schedule, 40 epochs, batch 64; others not stated.
- Pseudo-labelling / distillation: 50% of each batch from soundscape clips with pseudo-labels (2024 3rd place style), 4 iterations; for the 70-species model labels normalised by subtracting the min; BirdNET-extracted soundscape clips (conf > 0.1) for aves models; linear model merge of 3 checkpoints for v2s models (destroys hgnetv2).
- Inference: OpenVINO async inference queue; SED quantised with NNCF; yokuyama TTA averages raw and peak-normalised (0.1) mel; smoothing [0.1, 0.3, 1.2, 2.4, 1.2, 0.3, 0.1] for CNN; ensemble of min-max scaled logits with weighted mean; per-soundscape max-logit postprocessing (2024 3rd place) + min-max + power p=0.5; single yokuyama CNN ~3 min.
- Reported effects (public / private): all-species SED baseline 0.866 / 0.873, pseudo iter1 0.894 / 0.893, iter2 0.898 / 0.900, merge iter2+iter1+baseline 0.891 / 0.908, merge iter4+3+2 0.894 / 0.908; RihanPiggy ensemble 0.916 / 0.906; yokuyama 5 s CNN 0.855 / 0.858, 8 s 0.854 / 0.851, 5 s + 8 s + TTA 0.861 / 0.860; soundscape postprocessing ~+0.01; final 0.924 / 0.922. Human-in-the-loop label cleaning about +0.02 private. DINOv2 ViT-S high 0.88s private but too slow.
- Did not work: 60 s SED; taxonomic and SNR auxiliary losses; amphibia/mammalia/insecta experts; birdvocal clip extraction; separate mixup per taxon; 2024 2nd place PL; peak (RMS-like) sampling; KD from BirdNET/birdvocal logits; insect-only mixup (hurt private); pseudo-labelling for yokuyama CNNs; CQT and PCEN front ends; smoothing in the ensemble.

#### Rank 8: Starry (Kaggle discussion post, no attached writeup)
- Front end: mel_bin 192, f_min/f_max "40/140000" (sic, likely 14000), n_fft 2048, win 1024, hop 512; train 10 s, infer 5 s; sample rate not stated.
- Model / weights: SED tf_efficientnetv2_b3 (pretrained on BirdCLEF 2021 to 2024 data with BCE), SED eca_nfnet_l0, CNN seresnext26t.
- Head / pooling: SED attention head; CNN backbone then mean over frequency, max over time, linear (AdaptiveAvgPool version failed).
- Label handling: human voice removed; circle padding for short audio.
- Loss: BCE, later weighted BCE; online loss = BCE(offline PL) + BCE(online clip PL) + BCE(online frame PL) + KL(online clip soft) + KL(online frame soft).
- Augmentations: hard mixup (mixed audio, label = clamp(label_a + label_b, 0, 1)); linear and step FilterAugment.
- Schedule: not stated; dropout 0.2, drop_path 0.1.
- Pseudo-labelling / distillation: 10 s chunks, threshold 0.4; MLD knowledge distillation on soundscapes (2024 solution); two-direction KD (2023 solution); online pseudo-labels.
- Inference: TTA following yokuyama 2024; smoothing; single SED ~21 min; 3 models; export not stated.
- Reported effects (public, single SED): baseline 0.842, + TTA 0.848, + voice removal and circle padding 0.858, + MLD KD 0.870, PL without KD 0.872, PL with KD 0.884, + low-rank power PP 0.888, + hard mixup 0.889, + online PL 0.893, + linear filteraug 0.897, + step filteraug 0.903, + weighted BCE 0.905, + dropout/droppath + two-direction KD 0.910. CNN 0.897; ensemble 0.916 with PP, 0.924 without; an unselected 2 SED + 3 CNN sub scored 0.921 / 0.925.
- Did not work: low-rank power PP on the strong ensemble; KD on the CNN; AdaptiveAvgPool CNN.

#### Rank 9: finally not overfitting (Kaggle writeup)
- Front end: SED 32 kHz, n_fft 2048, n_mels 256, f_min 20, f_max 16000, img 384, hop = 5 x SR // 383, AmplitudeToDB top_db 80; CNN n_mels 128, 20 to 14000 Hz, hop 1024; SED trained on 10 s, CNN on 5 s; fmax minus 2000 at inference.
- Model / weights: SED efficientnetv2_b3, eca_nfnet_l0, seresnext26t (2023 2nd place code); CNN efficientnet_b0 from a public notebook.
- Head / pooling: SED; CNN.
- Label handling: only 2025 data; 50% of human voice removed ("removing all the human voice will hurt").
- Loss: SED FocalBCE; CNN CE early then BCE.
- Augmentations: PitchShift, Shift, Sumix p=0.5 (raw); Mixup2, time masking, FilterAugment p=0.5, FrequencyMasking p=0.5, PinkNoise p=0.5 (mel); RMS sampling; EMA.
- Schedule: not stated.
- Pseudo-labelling / distillation: 1 stage; ensemble labels every 10 s chunk, top 10% classes kept as soft labels, others zero.
- Inference: ONNX; 10 s input with 2 s window TTA; smoothing [0.2, 0.6, 0.2]; weighted average of 3 models (2 v2_b3 seeds + seresnext26t); 4-model run "took about 1m20s on ten 60-second soudscapes" but timed out with ONNX multi-threads.
- Reported effects: PL +0.02 LB; smoothing +0.005 to 0.01; fmax minus 2000 +0.002; singles v2_b3 0.903 / 0.913, 0.904 / 0.915, 0.896 / 0.915, seresnext 0.899 / 0.908; final 0.913 / 0.921; missed 0.913 / 0.922; post-deadline 4-model single-thread 0.924 private; top-3-segment PL resampling 0.891 LB / 0.916 private; max-mean PP minus 0.007 LB / +0.001 to 0.003 private.
- Did not work: raw signal model; rank average; energy-weighted RMS; common-name auxiliary target; low-rank power PP; Gaussian noise.

#### Rank 10: lhwcv (Kaggle writeup)
- Front end: mel resolutions 384x160, 384x256, 320x192, 320x160; fmin 0, fmax 16000; n_fft 1536/2048; train 10/15 s, infer 5 s.
- Model / weights: ConvNeXt Tiny, EfficientNetV2-S.
- Head / pooling: SED.
- Label handling: speech-containing samples removed (train_audio_clean); segments without the target species removed by a trained model at 5 s steps (train_audio_clean_v2); label smoothing.
- Loss: CE + 0.1 x mean penalty relu(neg logit minus (minus 5)) over the lowest 95% of negatives; some models also penalise low-confidence positives.
- Augmentations: additive mixup, frequency and time masking, flip, with and without noise.
- Schedule: AdamW + CosineAnnealingLR, LR 2e-4 or 3e-4 ("2/3*e-4"), WD 1e-3/1e-4; epochs, batch, folds not stated.
- Pseudo-labelling / distillation: iterative; stage 1 soft labels, low/high thresholds keep confident negatives and positives, ambiguous excluded; stage 2 relabels (pp_data_clean).
- Inference: smoothing [0.02, 0.08, 0.8, 0.08, 0.02]; per-class blend with the class mean, alpha from 0.1 to 0.3 by reference frequency; 10 models; export not stated.
- Reported effects: initial ordering SED + CE > SED + FocalBCE > CNN + FocalBCE > CNN + CE; ConvNeXt Tiny 320x192 0.901 / 0.914; 3x ConvNeXt 0.908 / 0.921; EffV2-S 384x160 0.904 / 0.906; EffV2-S 384x256 0.896 / 0.914; 10-model ensemble 0.915 / 0.921.
- Did not work: plain CE on ConvNeXt (many false positives).

#### Rank 11: Baiph (Kaggle writeup)
- Front end: 32 kHz, n_mels 256, image 300, f_min 90 or 50, f_max 14000, n_fft 1536 or 1024, hop 535, normalized; 10 s clips.
- Model / weights: tf_efficientnetv2_b3, tf_efficientnetv2_s (2023 2nd place SED code).
- Head / pooling: SED.
- Label handling: classes expanded from 206 to 316 with 110 past-competition classes of < 10 samples (CV idea failed, LB improved); max 500 samples per class, classes < 10 upsampled; voice removed only from part of CSA.
- Loss: CE (vs BCE 0.83 to 0.88 "in multiple models"); pseudo-label loss down-weighted.
- Augmentations: not stated.
- Schedule: batch 96 + pl_batch 16; others not stated.
- Pseudo-labelling: entropy screening (2024 10th place): keep lowest-entropy 20% of chunks, per class zero values below the 92nd percentile; concatenated with real data.
- Inference: 5 x v2b3 + 1 x v2s; smoothing [0.1, 0.2, 0.4, 0.2, 0.1] then 0.8 x value + 0.2 x class mean (2024 6th place, ~+0.001); export not stated.
- Reported effects: final 0.920 public / 0.919 private.
- Did not work: CNN; RMS sampling; removing all human voices.

#### Rank 12: 223223223 (Kaggle writeup)
- Front end: 32 kHz, window 2048, hop 512, fmin 20, fmax 16000, mel_bins 512; random 5 s crops avoiding voice segments (kdmitrie notebook).
- Model / weights: stage 1 teacher mixnet_s, regnety_008, mnasnet_small.lamb_in1k, resnet18.a1_in1k, tinynet_a.in1k, seresnext26t_32x4d, resnet34d, resnet26d; later also convnextv2_nano.fcmae_ft_in22k_in1k_384.
- Head / pooling: SED with attention along the frequency axis (2023 3rd place); minority-class SED head trained on frozen backbone for classes with <= 100 samples, attached at inference.
- Label handling: secondary labels treated as primary; weighted batch sampler as in 2023 1st place.
- Loss: BCE.
- Augmentations: Gain, GainTransition, AddGaussianNoise, AddGaussianSNR, time shift, MixUp with max label (waveform); SpecAugment, MixUp (mel).
- Schedule: no local validation; checkpoint soup of epochs 30 to 50; EMA 0.999.
- Pseudo-labelling / distillation: 2-A: top 10 class probabilities x 2, rest 0, mixed into batches with p=0.4; 2-B: raw probabilities for all classes (KD), batch 64 = 16 train_audio + 48 soundscape; 2nd iteration dropped both LBs but models kept for diversity.
- Inference: OpenVINO; 12 SED models (3 sets); weighted moving average + file-level average (2024 6th place).
- Reported effects: stage 1 ensemble 0.889 / 0.902; postprocessing "≈ 0.07–0.08" (as written; likely 0.007 to 0.008, **UNVERIFIED**); final 0.904 / 0.918.
- Did not work: pretraining on past data; Aves-only model (< 0.810 public); 10 s training segments; duration-prediction postprocessing; 2.5 s shift TTA with postprocessing.

#### Rank 13: H&K&Z (Kaggle writeup)
- Front end: not stated; inference on 5 s.
- Model / weights: 2023 2nd place SED code with v2s; seresnext26t; v2_b3.
- Head / pooling: SED.
- Label handling: human voice removed with duration recomputed; training data cleaned by a teammate; rare-species subset models (2024 6th place inspired).
- Loss: not stated.
- Augmentations: Sumix instead of mixup on raw audio.
- Schedule: not stated.
- Pseudo-labelling: step-1 model pseudo-labels soundscapes in 5 s chunks, random sampled into training audio.
- Inference: ensemble; postprocessing by a teammate (+0.004); export not stated.
- Reported effects: base 0.84 to 0.85; voice removal +0.003; Sumix +0.01; cleaning +0.003 (0.865 public); pseudo-labels +0.03 to 0.04; seresnext26t 0.899, v2_b3 0.901; rare-species models "+0.1" and ensemble "(+0.04)" as written (implausible magnitudes, **UNVERIFIED**); subset models "+0.01+".
- Did not work: other backbones than v2s family "none of them was better".

#### Rank 14: Kelvin & Yevhenii (Kaggle writeup)
- Front end: 32 kHz, mel_bins 128, fmin 40, fmax 15000, nfft 1024, hop 512; random 10 s segments.
- Model / weights: tf_efficientnetv2_m.in21k only.
- Head / pooling: SED (also a CNN variant).
- Label handling: not stated.
- Loss: not stated.
- Augmentations: sumix p=1 (waveform); mixup p=1, 3 time/frequency masks p=0.5, horizontal flip p=0.5, random erasing p=0.5 (spectrogram).
- Schedule: not stated.
- Distillation: several KD rounds on train audio + soundscapes; targets = 0.3 x full-audio average (1 s stride) + 0.7 x 10 s chunk teacher labels; teacher chosen by LB.
- Inference: OpenVINO; simple average of 3 checkpoints; smoothing [0.1, 0.8, 0.1].
- Reported effects: best single SED private 0.922 (unselected); CNN 0.894.
- Did not work: not stated.

#### Rank 26: Salman Ahmed (Kaggle writeup)
- Front end: 32 kHz; n_mels 384, f 0 to 16000, n_fft 3072, hop 420; or n_mels 448, f 50 to 16000, n_fft 4096, hop 334; normalized; dB clipped to [-80, 0]; 15 s RMS-sampled chunk split into 3 x 5 s, max over segments for backprop.
- Model / weights: 3 CNNs + 1 SED in stage 1; 4 CNNs stage 2; backbones not stated in the writeup (notebook title suggests EfficientNet and NFNet, **UNVERIFIED**).
- Head / pooling: max over 3 segment logits.
- Label handling: human sound filtered; CSA recordings re-augmented with 30% human sound at p=0.5.
- Loss: FocalBCE.
- Augmentations: Mixup p=1, LocalGlobal Stretch, time/frequency shift, time/frequency masking, Gaussian noise (spectrogram).
- Schedule: batch 32; model soup of epochs 12 to 15; stage 2 fine-tune 7 epochs on pseudo labels only.
- Pseudo-labelling: train-audio 5 s chunks kept if max prob matches the primary label; soundscape pseudo labels; batch 96 train segments + 5 soundscapes (5 x 12 chunks).
- Inference: not stated beyond notebook link.
- Reported effects: stage 1 singles 0.865 to 0.872, ensemble 0.886; stage 2 0.909 / 0.908; RMS sampling "much better" than random; "No Call" class model 0.885 private (missed).
- Did not work: adding No Call (hurt public).

#### Rank 28: We are birds (Kaggle writeup)
- Front end: 5 s RMS-based random sampling (best of 3 random 5 s windows by energy); mel params not stated.
- Model / weights: efficientnetv2_b3, efficientnet_b0, efficientnetv2_s, seresnext26t_32x4d, eca_nfnet_l0.
- Head / pooling: SED.
- Label handling: segment-based voice removal: split on silences (amplitude < 0.001, > 0.3 s), keep lowest-voice segments when multiple; primary + secondary = 1.0.
- Loss: not stated.
- Augmentations: mixing with pseudo-labelled soundscape clips, random amplitude factors.
- Schedule: batch 128 during PL fusion with LR scaled; backbone-specific epoch counts.
- Pseudo-labelling: 2 rounds; mixing probability linearly increased with epochs, 0.2 to 0.5 optimal; target = max(train label, pseudo label); fixed 35% / 45% unstable.
- Inference: smoothing 0.2-0.6-0.2 (0.8/0.2 at boundaries); weighted ensemble 0.2 / 0.1 / 0.2 / 0.4 / 0.1.
- Reported effects (public / private): v2_b3 0.878 / 0.893, b0 0.868 / 0.896, v2_s 0.875 / 0.899, seresnext 0.885 / 0.898, nfnet 0.866 / 0.886, ensemble 0.893 / 0.909.
- Did not work: fixed PL probabilities; CNN models early on.

#### Rank 29: Toads & Locust (Kaggle writeup)
- Front end: 256 x 313 inputs (2x, 3x, 4x, 6x segments); standardised with global mean/std from ~10k samples; train 10, 15, 20, 30 s, infer 5 s.
- Model / weights: EfficientNet-B3 (single-channel stem, ImageNet), ResNeSt-50 (wider stem 64 to 128, ImageNet), NFNet-l0 (single-channel, tuned layer norms).
- Head / pooling: not stated.
- Label handling: not stated.
- Loss: multi-class focal, gamma 1.5, alpha 0.25.
- Augmentations: time shift ±10 frames, freq shift ±5 bins, SpecAugment (time <= 15, freq <= 6), 50% mixup.
- Schedule: AdamW lr 2e-4, wd 1e-5, cosine with 3-epoch warmup; top-5 checkpoints by validation LRAP averaged; final trained on all data.
- Pseudo-labelling: not stated.
- Inference: ONNX; blend EfficientNet 0.48, ResNeSt 0.32, "ConvNeXt" 0.20 (writeup names ConvNeXt in the blend but NFNet in the backbone list, internal inconsistency).
- Reported effects: 0.902 public / 0.906 private.
- Did not work: not stated.

#### Rank 38: Hatol (Kaggle writeup)
- Front end: N_FFT 1024, HOP 64, N_MELS 148, FMIN 20, FMAX 16000; middle 5 s of each clip.
- Model / weights: EfficientNet-B0 (also tried EfficientNetV2-S 0.843); later pretrained on BirdCLEF 2021 to 2024.
- Head / pooling: GeM pooling on layer 3 and 4 features (Model 2); adaptive pooling variant.
- Label handling: Silero VAD voice removal; primary = 1, secondary = 0.75.
- Loss: BCE.
- Augmentations: time/frequency masking, random brightness/contrast, high- and mid-frequency boost, dynamic range compression/expansion, frequency shift, broadband noise, time blur; Mixup alpha 0.15 (Model 1) and 0.5 (Model 2); denoiser variant.
- Schedule: not stated.
- Pseudo-labelling: average predictions on soundscape 5 s chunks as new labels.
- Inference: Quantile-Mix ensemble alpha 0.5 of 3 own CNNs + public SED outputs.
- Reported effects: 0.817 to 0.835 with PL; Model 2 0.855; 3-CNN ensemble 0.868; + public SEDs 0.893; pretraining single 0.855 to 0.868; final 0.894 public / 0.902 private. Writeup self-reports "41st place" out of 2,162 teams (API rank after cleaning: 38).
- Did not work: energy and random segments; adaptive pooling, denoiser, NatureLM-audio segment extraction, 3-channel mels, cutmix, teacher-student; own SED above 0.841.

#### Rank 147: C R Suthikshn Kumar (Kaggle writeup)
- Front end / training: not stated (based on public notebooks).
- Model / weights: eca_nfnet_l0 and seresnext26t_32x4d.bt_in1k (timm).
- Inference: two submissions blended with weights [0.85, 0.3]; smoothing 0.2 / 0.6 / 0.2; power adjustment for non-top-k classes; outputs rounded to 4 decimals.
- Reported effects: not stated; writeup says "146th rank".
- Did not work: not stated.

#### CEUR paper_256: Sydorskyi & Gonçalves (2nd place, team volodymyr vialactea)
- Covered in the Rank 2 block above (that block merges the Kaggle writeup with this paper). Paper reports 0.925 public / 0.928 private (API 0.92553 / 0.92893).

#### CEUR paper_249: Miyaguchi, Gustineli, Cheung (DS@GT; Kaggle rank not stated)
- Front end: STSG: 32 kHz, window 8,000 samples, overlap 0.5, hop 4,000 samples, 768 mel bands, 8 frames per second (40 tokens per 5 s); PCA to 128 dims (87% variance); Faiss K-means codebook 16k tokens (v1 used 128 mels / 20 MFCCs).
- Model / weights: transfer-learning baselines from the Bioacoustics Model Zoo: BirdNET, Perch, BirdSetConvNeXT, BirdSetEfficientNetB1, RanaSierraeCNN (HawkEars, YAMNet not run on LB); STSG = Gensim Word2Vec skip-gram, vector_size 384 (Table 2a), window 80, negative 5, ns_exponent 0.0, sample 1e-5, min_count 1.
- Head / pooling: frozen embeddings averaged over the 5 s frame (windows overlapping >= 50%) into a linear-ReLU-linear head (512 hidden); STSG averages token embeddings per 5 s.
- Label handling: surrogate 20-species validation task; not stated otherwise.
- Loss: CrossEntropyLoss (head); student-teacher KL divergence to Perch logits with T = 3.
- Augmentations: not stated.
- Schedule: Word2Vec ~100 epochs reasonable, overfits after ~70 in v2.0/2.1; heads 7 to 19 epochs.
- Pseudo-labelling / distillation: STSG student distilled from Perch on unlabeled soundscapes (student worse: macro F1 0.47 vs 0.56 direct).
- Inference: Perch converted to TFLite (17.0 s to 1.4 s per file, ~16 min projected); STSG 0.5 s per file (~6 min).
- Reported effects (public / private): BirdNET 1 s step 0.719 / 0.718; 2.5 s step 0.715 / 0.721; Perch TFLite 0.729 / 0.711; BirdSetEfficientNetB1 0.810 / 0.778 (best); BirdSetConvNeXT 0.768 / 0.756; RanaSierraeCNN 0.617 / 0.643; STSG v2.1 0.559 / 0.520.
- Did not work: student-teacher pretraining on STSG; smaller Word2Vec windows (minus 0.013); subsample 1e-6. Code: https://github.com/dsgt-arc/birdclef-2025. Note: the CLEF overview describes this note as MFCC to 256 tokens with a transformer student running under 5 minutes; the paper itself reports 768-band mel tokens, a 16k codebook, a linear head, and ~6 min, so prefer the paper.

#### CEUR paper_254: Gokulnath, Das, Gaikwad, Senthilnathan, Sawant (UCSD, team "echo"; Kaggle rank not stated)
- Front end: 32 kHz; 5 s segments; 3,200-bin binary frequency-activation vector (5 Hz bins, 0 to 16 kHz, adaptive threshold at the 76.7th percentile); 128-band log-mel (50 to 16,000 Hz, FFT 2048, hop 512) mean/std per band + binary mask at the 90th percentile; latitude, longitude, one-hot collection.
- Model: 206 independent XGBoost binary classifiers (Random Forest earlier): n_estimators 100, max_depth 6, learning_rate 0.1, tree_method hist, eval_metric logloss. No neural backbone.
- Label handling: primary = positive; secondary optional positive with weight 0.5; positive/negative weights balanced per species; species without a model get 0.001.
- Augmentations: time shift ±0.5 s, pitch shift ±2 semitones, mixup between taxonomically similar species; up to 5 synthetic variants (pitch shift, time stretch, noise) for 31 species with F1 0.0.
- Schedule: 5-fold stratified CV (fewer folds for < 5 positives).
- Pseudo-labelling: none stated.
- Inference: non-overlapping 5 s chunks into all 206 classifiers; export not stated.
- Reported effects: 0.568 public / 0.561 private; plukit1 F1 0.00 to 0.72 after augmentation; their own EfficientNet from scratch 0.613 / 0.609.
- Note: the paper states the "top team" scored 0.915 public / 0.902 private with a BirdNET ensemble; this contradicts the API leaderboard (1st 0.93376 / 0.93067) and should not be cited.

#### CEUR paper_259: Tan & Wang (Foshan University, team "Hathaway Tan", self-reported rank 1455th)
- Front end: 10 s non-overlapping slices (78,579 segments; zero padding); 13 MFCCs + first and second derivatives; 128 mel bands; FFT 1024, hop 512; per-sample z-score; both reshaped to 224 x 224; at test, each 5 s clip is concatenated with itself to make 10 s.
- Model / weights: dual branch, ResNet50.a1_in1k (ImageNet-1k) and ConvNeXtV2_pico.fcmae; features concatenated, then a fully connected layer. Which feature feeds which branch: the CLEF overview says MFCC to ResNet50 and Mel to ConvNeXt-v2; the paper text does not state it explicitly.
- Loss: BCEWithLogitsLoss.
- Schedule: 30 epochs with early stopping; AdamW lr 0.001, cosine to 1e-6; 3-fold stratified CV, best fold model by AUC.
- Augmentations, pseudo-labelling, export: not stated.
- Reported effects (34% / 66% test): ResNet pretrained + ConvNeXt pretrained 0.738 / 0.763; ResNet pretrained + ConvNeXt scratch 0.751 / 0.771 (best); ResNet scratch + ConvNeXt pretrained 0.722 / 0.726; both scratch 0.732 / 0.731.
- Did not work: pretrained ConvNeXt branch.

### Cross-cutting notes for drafters

- Pseudo-labelling of train_soundscapes is universal in the top 10: every writeup from ranks 1 to 10 uses it (1, 2, 3, 4, 5, 6, 7, 8, 9, 10). Multi-round iteration paid off for 1 (4 rounds, public 0.909 to 0.93), 2 (2 to 3 rounds), 5 (2 rounds after 4 to 5 self-distillation rounds), 6, 7 (4 rounds), 10; 9 used a single round. Noise control on pseudo-labels recurs: power transform (1), zero below 0.1 and keep max > 0.5 (2), top 10% classes only (9), two thresholds (10), threshold 0.4 (8), min subtraction (7).
- How pseudo-labels enter training differs and matters: 1 mixes every train clip 0.5/0.5 with a soundscape clip (ratio 1.0 beat 0.25 to 0.75); 2 swaps a clip in with p=0.4; 5 and 7 use 1:1 / 50% batch shares; 28th (outside top 10) used a progressive probability.
- SED heads dominate: 1, 2 (one pipeline), 4, 5, 6, 7, 8, 9, 10, with CNN heads added for ensemble diversity at 3, 7, 8, 9; 5 reports CNNs did not work. The 2023 2nd place SED code is reused by 9 and by 11 and 13.
- Loss is not settled: CE at 1 and 10 (and 11 reports BCE to CE gave 0.83 to 0.88); Focal/BCE at 2, 3, 5, 9; a soft pairwise AUC loss at 4, credited for a +7 place private rise.
- Longer context beats 5 s for training: 20 s at 1, 10 s at 4, 5, 7, 8, 9, 10; 2 stayed on 5 s. High mel resolution recurs (224 bins at 1, 256 at 4, 7, 9, 10). The 1st place author ties this to narrow-band insect and frog calls.
- External data and pretraining: XC pretraining is decisive for 2 (+0.03 public) and used by 8 (2021 to 2024 data); 4 found "Any kind of pretraining" unhelpful; extra target-species XC hurt 1 but a 700-species Amphibia/Insecta XC model helped (+0.002 to 0.003). Expert or taxon-split models: 1 (Amphibia/Insecta), 7 (species-subset experts); 7 found non-aves experts did not help.
- Inference budget tooling: OpenVINO at 1, 5, 7 (with NNCF quantisation), 12; ONNX at 3 and 9 (9 lost a top 5 finish to an ONNX multi-thread timeout). Overlapping-window TTA and temporal smoothing at 1, 5, 7, 9, 10; per-soundscape max-based postprocessing at 2 and 7.
- Public LB was the validator for most top teams (1, 2 after 0.9, 3, 10 stated), and public tracked private well this year: 7 of the public top 10 stayed in the private top 10, and the 8th place author notes "this year the private LB is perfectly consistent with publicc LB" (sic).

### UNVERIFIED items in this section: 7

- 1st place writeup's claim that equal ensemble weights gave "the best private submission, with a score of 0.935": exceeds the API's private top score of 0.93067; likely a typo or an unselected run.
- Kaggle ranks of the DS@GT (paper_249) and team echo (paper_254) working-note teams: not stated. Tan & Wang's 1455th is self-reported only.
- LifeCLEF 2025 umbrella overview (Picek et al., Springer): known only from the citation in the BirdCLEF+ overview; not fetched.
- 12th place postprocessing gain written as "≈ 0.07–0.08" (likely 0.007 to 0.008).
- 13th place gains written as "+0.1" (rare-species models) and "(+0.04)" (ensemble): magnitudes implausible against its final 0.91858 private.
- 26th place backbones: not named in the writeup body (only the notebook title hints at EfficientNet and NFNet).
- Tan & Wang branch-to-feature assignment (MFCC to ResNet50, Mel to ConvNeXt-v2) comes from the CLEF overview only; the paper does not state it explicitly.

Source conflicts (documented, not unverified): 2nd place label smoothing 0.005 (Kaggle) vs 0.05 (paper) and NFNet LR 1e-4 (Kaggle) vs 1e-3 (paper); 29th place blend names ConvNeXt but lists NFNet as a backbone; Hatol self-reports 41st (API 38); Suthikshn Kumar self-reports 146th (API 147); team/competitor/submission counts differ across API, recap, and overview.

