# Kaggle Audio and Speech: Writeup Bank, Part 2 (2020-2022 bioacoustics + G2Net)

Built 2026-12-08 for `.claude/plans/kaggle-audio-speech-series.md` (Wave 0). Scope: Cornell Birdcall Identification (`birdsong-recognition`), Rainforest Connection Species Audio Detection (`rfcx-species-audio-detection`), BirdCLEF 2021, G2Net Gravitational Wave Detection (2021), BirdCLEF 2022, plus a top-3-only section for G2Net Detecting Continuous Gravitational Waves (2022-23).

## How this bank was verified (read first)

- **Primary source = Kaggle's own JSON endpoints** via `.claude/scripts/kaggle-api.sh` (anonymous session + XSRF cookie):
  - `competitions.CompetitionService/GetCompetition`: dates, `totalTeams`, `reward`, metric name, daily submission cap.
  - `competitions.PageService/ListPages`: Evaluation, Data, Timeline, Prizes, Code Requirements and Rules text. Metric definitions and runtime limits are quoted from these pages.
  - `competitions.LeaderboardService/GetLeaderboard`: final private LB (rank, score) joined to public rank and the `teams` array; `solutionWriteUpUrl` gives each team's linked writeup.
  - `discussions.WriteUpsService/GetWriteUpBySlug {slug, competitionName}`: full markdown of every LB-linked writeup (all of them, at any rank).
  - `discussions.DiscussionsService/GetTopicListByForumId` (`sortBy:"TOP"`, paged with `page`, 20 per page, every page of every forum) to find solution posts not linked from the LB; then `GetForumTopicById` (with comments, first message) for those.
- Kaggle rate-limited (HTTP 429) the writeup fetches; they were rerun sequentially with backoff until every LB-linked writeup was on disk. No writeup was skipped for rate limits.
- **CLEF working notes**: CEUR-WS Vol-2936 (LifeCLEF 2021) and Vol-3180 (LifeCLEF 2022) PDFs were downloaded and read as text: the two BirdCLEF overview papers plus every BirdCLEF team paper listed in each volume.
- External GitHub READMEs were fetched only where a top-3 writeup defers its detail to them; each such fact is marked with its source.
- Every writeup read (any rank) has a "Technique blocks, every writeup" entry: front end, backbone, head, label handling, loss, augmentations, schedule, pseudo-labelling, inference, reported CV/LB effect per technique, what did not work, compute; "not stated" where the writeup is silent.
- "N writeups found" counts LB-linked Kaggle writeups plus extra forum solution posts read; title-only posts are listed but not counted as read.
- Every decision-log quote was checked verbatim against the fetched writeup text. A decision-log row the writeup does not support is written "not stated".
- **UNVERIFIED** marks anything that could not be confirmed from a primary source, or where two primary sources disagree (the disagreement is stated).

### Open questions from the plan, settled here

- **BirdCLEF 2022 scored species: 21** (15 endemic Hawaiian + 6 introduced), per the official overview paper (Kahl et al., CEUR-WS Vol-3180 paper-154); training covered 152 species.
- **Inference time limits (Code Requirements pages):** Cornell Birdcall: CPU <= 9 h, GPU <= 2 h. BirdCLEF 2021: CPU <= 9 h, GPU <= 3 h. BirdCLEF 2022: CPU <= 9 h, GPU <= 9 h. All three: internet disabled, free public external data and pretrained models allowed. RFCx and both G2Net competitions have no Code Requirements page: CSV submissions.



## Cornell Birdcall Identification (`birdsong-recognition`)

### Facts
- Opened 2020-06-15; final submission deadline 2020-09-15 23:59 UTC (API). Entry and team-merger deadline 2020-09-08 (Timeline page).
- Teams: 1,390 (API totalTeams).
- Prize pool: USD 25,000 (API); 1st $12,000, 2nd $8,000, 3rd $5,000 (Prizes page).
- Metric: "row-wise micro averaged F1 score" (Evaluation page; API metric name "F-Score Beta (Micro)"). For each `row_id`/time window, submit "a space separated list of the set of unique `birds` that made a call beginning or ending in that time window"; if there are no bird calls in a window, "use the code `nocall`" (Evaluation page). So `nocall` is a scored label in its own right: predicting it on an empty window is a true positive, and predicting a bird there is a false positive.
- Site structure: three test sites. "Sites 1 and 2 are labeled in 5 second increments, while site 3 was labeled per audio file" (Evaluation page). Site 3 rows have null `seconds` and "needs lower time resolution predictions" (Data page). In practice site 3 is a file-level tagging task inside a 5 s detection task.
- Data: train = "short recordings of individual bird calls" uploaded to xeno-canto, with `ebird_code` (primary label), `secondary_labels`, recordist, location, date metadata (Data page). Hidden test = "approximately 150 recordings in mp3 format, each roughly 10 minutes long", from "three separate remote locations in North America" (Data page). Two example soundscapes (`BLKFR-10-CPL_20190611_093000.pt540.mp3`, `ORANGE-7-CAP_20190606_093000.pt623.mp3`) from the California Academy of Sciences, with finer-grained labels than the hidden test (Data page). Class count 264 species (43rd and 6th place writeups; 6th's code uses shape `(264,)`). Train size: around 100 files per class (1st place writeup); 2nd place says he "manually went through 20 thousand training files".
- Public/private split: "public LB was only 27%" (6th place writeup; not on the facts pages).
- Code competition: CPU notebook at most 9 h, GPU notebook at most 2 h, no TPUs for submission, "No internet access enabled", file must be `submission.csv` (Code Requirements page).
- External data: "External data, freely & publicly available, is allowed. This includes pre-trained models." (Code Requirements page). The widely used external set was Rohan Rao's (Vopani's) extended xeno-canto crawl (4th, 6th, 7th, 10th, 13th writeups).
- Daily submissions: 2 (API maxDailySubmissions).

### Final private leaderboard, top 10
| Rank | Team | Private | Public rank | Writeup |
| --- | --- | --- | --- | --- |
| 1 | Ryan Wong | 0.681 | 7 | yes (183208) |
| 2 | Niw | 0.677 | 3 | yes (183269) |
| 3 | Is this a Pigeon? | 0.675 | 4 | yes (183199) |
| 4 | [DimaBert]UsuSani | 0.670 | 6 | yes (183339) |
| 5 | The Birds by Alfred Hitchcock | 0.669 | 5 | yes (183300) |
| 6 | Deepでポン🎶 | 0.668 | 2 | yes (183204) |
| 7 | [CP-JKU] Three Geese and a GAN | 0.668 | 13 | yes (183571, summary post only) |
| 8 | 这也太难了吧 | 0.663 | 15 | yes (183223) |
| 9 | Dee is a BIRD | 0.658 | 11 | yes (183315) |
| 10 | Barázdabillegető | 0.649 | 20 | yes (183407) |

Moderate shake-up at the top: the winner was 7th on public and 10th place was 20th on public, while 2nd to 6th were all public top 6. The public leader (Colibri) fell to 39th, and the biggest riser with a writeup, HOPE, went from public rank 360 to 21st.

### Writeups found
21 writeups found (all files in `wu/birdsong-recognition/`), plus 2 forum topics that are not writeups.

| Rank | Team | URL | Key idea (one line) |
| --- | --- | --- | --- |
| 1 | Ryan Wong | https://www.kaggle.com/competitions/birdsong-recognition/writeups/ryan-wong-1st-place-solution | DenseNet121 SED on 30 s clips, 13 models, 4-of-13 vote with clip AND frame thresholds of 0.3 |
| 2 | Niw | https://www.kaggle.com/competitions/birdsong-recognition/writeups/niw-2nd-place-solution | Hand-cleaned 20k train files, heavy domain augmentations (low-pass, power contrast, non-bird sounds), file-level boost |
| 3 | Is this a Pigeon? | https://www.kaggle.com/competitions/birdsong-recognition/writeups/is-this-a-pigeon-3rd-place-solution | 5 s CNNs with union-target mixup and test-derived background noise; neighbour-window sum and top-3 cap |
| 4 | [DimaBert]UsuSani | https://www.kaggle.com/competitions/birdsong-recognition/writeups/dimabert-ususani-4-th-place-solution | EfficientNet B3-B5 on logmel + deltas, checkpoint averaging, F1 on example audio as validation |
| 5 | The Birds by Alfred Hitchcock | https://www.kaggle.com/competitions/birdsong-recognition/writeups/the-birds-by-alfred-hitchcock-5th-place-solution | Hand-built test-like validation with controlled nocall ratios; PANNs trained on long clips, inferred on 5 s |
| 6 | Deepでポン🎶 | https://www.kaggle.com/competitions/birdsong-recognition/writeups/deep-6th-place-solution-and-some-thoughts | 3-stage label correction (missing labels, then framewise OOF) with SED; 11 EMA models |
| 7 | [CP-JKU] Three Geese and a GAN | https://www.kaggle.com/competitions/birdsong-recognition/writeups/cp-jku-three-geese-and-a-gan-7th-place-solution-wr | BirdCLEF 2018 SED with PANN CNN, 30 s snippets, two-stage inference (20 s set, then 5 s search) |
| 8 | 这也太难了吧 | https://www.kaggle.com/competitions/birdsong-recognition/writeups/8th-place-solution | Mixing 3 clips without secondary labels; SED pseudo strong labels to fix secondary-label files; record-wise F1 CV |
| 9 | Dee is a BIRD | https://www.kaggle.com/competitions/birdsong-recognition/writeups/dee-is-a-bird-9th-place-solution | Noisy-Student EfficientNet + GRU + attention SED; ensemble by retraining one attention layer on 3 backbones |
| 10 | Barázdabillegető | https://www.kaggle.com/competitions/birdsong-recognition/writeups/bar-zdabilleget-10th-place-solution | CNN14 with additive noise datasets; eBird observation counts used for LB probing and thresholds |
| 13 | TMZ | https://www.kaggle.com/competitions/birdsong-recognition/writeups/tmz-13th-place-digest | Two-stage "hot slices" from OOF ensemble; union ensemble with nobird majority vote |
| 17 | 甜过初恋 | https://www.kaggle.com/competitions/birdsong-recognition/writeups/17th-place-solution-file-level-post-process | File-level post-process: a confident hit lowers that bird's threshold across the file |
| 18 | Birdcall of Duty | https://www.kaggle.com/competitions/birdsong-recognition/writeups/birdcall-of-duty-18th-place-solution-efficientnet- | 265th nocall class from freefield1010; masked secondary-label loss; synthetic CV that tracked LB |
| 21 | HOPE | https://www.kaggle.com/competitions/birdsong-recognition/writeups/hope-21st-place-write-up-stack-up | 1 s pseudo-labelled clips "stacked up" into 5 s mixtures; trusted CV, rose from public 360 |
| 33 | adityasinha | https://www.kaggle.com/competitions/birdsong-recognition/writeups/adityasinha-33rd-place-solution | Single-fold ResNeSt50, 3 mel window sizes as channels, nocall class from example audio |
| 36 | Oriental Honey-buzzard 🐦 | https://www.kaggle.com/competitions/birdsong-recognition/writeups/oriental-honey-buzzard-36th-place-solution | Power-domain logmel mixup, binary call/nocall ResNet18, primary/background multitask heads |
| 39 | Colibri | https://www.kaggle.com/competitions/birdsong-recognition/writeups/colibri-39th-place-solution-top1-at-public | Public #1: 1-8 kHz band, test-noise augmentation, self-attention over full files with logsumexp pooling |
| 43 | https://youtu.be/C8VeYWRBBZY | https://www.kaggle.com/competitions/birdsong-recognition/writeups/https-youtu-be-c8veywrbbzy-43rd-place-solution | Random Butterworth filters + soundscape overlays, silence cutting, ONNX for runtime, power-mean blend |
| 52 | yuvaramsingh | https://www.kaggle.com/competitions/birdsong-recognition/writeups/yuvaramsingh-my-solution-for-my-first-medal-silver | ResNet18 SED with Adaptive Auto pooling, 20 s mixing |
| 101 | В питере - пить | https://www.kaggle.com/competitions/birdsong-recognition/writeups/101st-place-solution-top-8 | ResNeSt50 + MobileNetV2; secondary-label model weak on public but best on private |
| 165 | Takamichi Toda | https://www.kaggle.com/competitions/birdsong-recognition/writeups/takamichi-toda-167-place-solution | DenseNet attention head from arXiv 1908.02876, SWA; long "did not work" list |
| n/a | (forum, not a writeup) | https://www.kaggle.com/competitions/birdsong-recognition/discussion/183265 | "Winning Solutions Collection" index topic |
| n/a | (forum, not a writeup) | https://www.kaggle.com/competitions/birdsong-recognition/discussion/183216 | "You could have gotten 34th place using XingJian Lyu's public weights": a public-weights baseline landed near 34th private |

### Decision log, 1st place (Ryan Wong)
| Step | Kind | What | Quote from writeup (verbatim, short) | CV / LB numbers |
| --- | --- | --- | --- | --- |
| 1 | Observation | The baseline PANNs SED model is very large for ~100 files per class | "the default SED model had over 80 million parameters" | not stated |
| 2 | Hypothesis | A smaller backbone will overfit less | "it was much smaller and wouldn't overfit as much as we only had around 100 files for each audio class" | not stated |
| 3 | Decision | DenseNet121 feature extractor, attention block 1024, tanh instead of clamp in attention | "I also replaced the clamp on the attention with tanh" | not stated |
| 4 | Observation | Local CV useless, LB used for feedback | "My CV didn't match the public LB at all, so I mainly relied on the LB for feedback." | not stated |
| 5 | Evidence | Positive-class loss term predicts LB direction better than F1 | "When loss value of `F_loss_1` increased it generally meant that it would do worse on the LB" | not stated |
| 6 | Experiment | Loss variant that randomly drops primary labels to boost secondary predictions, abandoned | "I gave up on the approach for the rest of the models since I was running out of time and resources" | used on 2 non-mixup models |
| 7 | Decision | Double threshold: bird must pass clipwise (30 s) and framewise (5 s) checks | "I used a threshold of 0.3 on the `framewise_output` and 0.3 on the `clipwise_output` to reduce the impact of false positives." | not stated |
| 8 | Evidence | Single models weak; the gain came from the ensemble | "generally ranged between 0.585-0.605 on the Public LB" | single models 0.585 to 0.605 public |
| 9 | Decision | Selected 4 votes of 13 over the public-best 3 votes | "I didn't select the 3 votes approach as I thought it was too risky" | 3 votes 0.617 public / 0.679 private; 4 votes 0.616 public / 0.681 private (README table) |
| 10 | Evidence | Second pick: 9 non-mixup models, 3 votes | "scored 0.676 private, 0.613 public LB" | 0.676 private / 0.613 public |

Pipeline summary (1st). PANNs-style SED (based on @hidehisaarai1213's public SED kernel) with a pretrained DenseNet121 CNN feature extractor, attention block reduced to 1024 and `torch.tanh` replacing `torch.clamp`. Front end: training on resampled 32 kHz wav (GitHub README); mel parameters not stated; 30 second clips for training, evaluation on 2 x 30 s clips per audio. Head: attention pooling with `clipwise_output` and `framewise_output`. Loss: `SedScaledPosNegFocalLoss` but "mainly used the default values, which was just BCELoss"; secondary labels enter via a `secondary_factor` mask. Augmentation: pink noise, Gaussian noise, Gaussian SNR, gain, SpecAugment, mixup on 4 of the models; README lists audiomentations AddBackgroundNoise and AddShortNoises built from generated pink noise. "No external data." Pseudo-labelling: not stated. Training: AdamW (weight decay 0.01), cosine annealing with warmup, batch 28, 50 epochs (no mixup) or 100 epochs (mixup). Inference: 10x TTA by repeating the clip in the batch with SpecAugment on; bird accepted for a 5 s window if clipwise > 0.3 and framewise > 0.3, then a vote. Ensemble: 13 models (4-fold no mixup, 4-fold mixup, 5-fold no mixup), 4 votes required. Compute: not stated in the writeup; README offers an optional GCP VM recipe with one `nvidia-tesla-t4`.

### Decision log, 2nd place (Niw)
| Step | Kind | What | Quote from writeup (verbatim, short) | CV / LB numbers |
| --- | --- | --- | --- | --- |
| 1 | Decision | Hand-cleaned the training set of segments without the target bird | "I manually went through 20 thousand training files and deleted large segments without the target bird." | not stated |
| 2 | Hypothesis | Test birds are distant, so high frequencies should be attenuated | "In the real world, the upper frequencies fade faster with distance" | not stated |
| 3 | Observation | Noise level trades recall for precision | "Increasing the noise level increases recall, but reduces precision." | not stated |
| 4 | Decision | Soft target for background birds | "For the main birds, the label was 1. For birds in the background 0.3." | not stated |
| 5 | Decision | Validate only on test-like files, not train records | "I didn't look at metrics on training records, but only on validation files similar to the test sample" | not stated |
| 6 | Experiment | Extra nocall class and pseudo-labels | "Added 265 class nocall, but it didn't help much"; pseudo-labels: "the quality decreased slightly" | not stated |
| 7 | Evidence | Power-mean blending beats plain averaging | "The rating slightly increased, compared to simple averaging." | not stated |
| 8 | Decision | File-level boost: a bird found in one segment is made more likely in the whole file | "If there was a bird in the segment, I increased the probability of finding it in the entire file." | not stated (best submission "sent 3 weeks ago and would have given me first place") |

Pipeline summary (2nd). Backbones: ImageNet-pretrained CNNs, best were EfficientNet-B0, ResNet50, DenseNet121 ("Large networks worked slightly worse than small ones"). Front end: precomputed mel spectrograms, sr = 21952, n_fft = 892, hop_length = 245, n_mels = 224, `len_chack` 448 (or 224), image 224 x 448; 5 s chunks for most models (one model on 2.5 s). Head/pooling: not stated. Loss: BCEWithLogitsLoss, primary 1, background birds 0.3. Augmentation: mix 1 to 3 files, raise the spectrogram to a power between 0.5 and 3 for contrast, slight speed up/slow down, non-bird sounds (rain, noise, conversations), white, pink and band noise, high-frequency attenuation with p = 0.5. Label handling: manual removal of target-free segments in ~20k files; 265th nocall class (helped little). Pseudo-labelling: tried, slightly worse. Post-processing: square predictions, average, take root; file-level boosting of birds detected in any segment. Ensemble: 6 models (one on 2.5 s, one on 150 classes), "did not work much better than an ensemble of 3 models" on 5 s and 265 classes. Compute: "a weak PC".

### Decision log, 3rd place (Is this a Pigeon?)
| Step | Kind | What | Quote from writeup (verbatim, short) | CV / LB numbers |
| --- | --- | --- | --- | --- |
| 1 | Hypothesis | Augmentation is the lever against train/test shift | "Data augmentation is the key to reduce the discrepancy between train and test." | not stated |
| 2 | Decision | Mixup with union targets so both birds must be predicted | "we define the target associated to `x` as the union of the original targets" | p = 0.5, Beta(5) |
| 3 | Experiment | Crops chosen by OOF confidence instead of random | "selecting them based on out-of-fold confidence was also used" | resnest50 (improved crops) 0.617 public, 0.620 private |
| 4 | Observation | No trustworthy validation | "We had no reliable validation strategy" | stratified 5 folds on first 5 s |
| 5 | Evidence | External data helped, public-tuned models overfit | "training with more data was the key, and that both our resnest were overfitting to public LB" | resnext50 0.606 / 0.675; resnext101 0.606 / 0.661; resnest50 0.612 / 0.641 (public / private) |
| 6 | Decision | Threshold, temporal smoothing and per-site aggregation | "For the site 3, we aggregate using the max" | T = 0.5, n = 3 for sites 1 and 2 |
| 7 | Evidence | A single model beat the blend on private | "Our best submission is actually the 5-fold ResNext50 alone" | 0.675 private |

Pipeline summary (3rd). Backbones: resnext50, resnext101 (both trained with additional xeno-canto recordings), two resnest50 (one with improved crops); 5 folds each (README weight names `_IDX`, 0 to 4). Front end: random 5 s crops; resampled 32 kHz wav (README); mel parameters not stated. Head/pooling and loss: not stated. Augmentation: Gaussian noise with SNR up to 0.5, 5 s background noise from the `bird-backgrounds` dataset (bird-free parts of the example test audio plus manually picked freesound bird-detection samples), union-target mixup (p = 0.5, Beta parameter 5), confidence-based crops. Label handling: secondary labels not stated. Pseudo-labelling: OOF confidence used for crop selection only. Training: 40 epochs (30 with external data), linear schedule with 0.05 warmup, lr 0.001, batch 64 (halved for resnext101). Inference/post-processing: zero predictions below T = 0.5; sites 1 and 2 sum each window with its two neighbours; site 3 aggregates with max; keep top n (n = 3 for sites 1 and 2, n by audio length for site 3). Ensemble: 4 models. Compute: "a single 2080Ti" for resnext101.

### Per-writeup technique blocks (ranks 1-10)

#### 1. Ryan Wong (https://www.kaggle.com/competitions/birdsong-recognition/writeups/ryan-wong-1st-place-solution)
- Front end: 30 second clips for training; evaluation on "2 30 second clips per audio"; 32 kHz resampled wav (GitHub README); n_fft, hop, n_mels, fmin/fmax not stated.
- Model / backbone: PANNs-style SED from @hidehisaarai1213's baseline, CNN feature extractor swapped for "a pretrained densenet121" (pretraining source not stated); attention block size reduced to 1024.
- Head / pooling: SED attention head with `clipwise_output` and `framewise_output`; "replaced the clamp on the attention with tanh".
- Label handling: secondary labels enter the loss through `secondary_labels` and a `secondary_factor` mask; for 2 non-mixup models, a variant "randomly removing the primary label predictions from the loss function, to try increase the secondary_label predictions"; nocall: not stated (handled by thresholds).
- Loss: `SedScaledPosNegFocalLoss` (gamma, alpha_1, alpha_0, secondary_factor) but "mainly used the default values, which was just BCELoss".
- Augmentations: pink noise, Gaussian noise, Gaussian SNR, gain; SpecAugmentation enabled; mixup on 4 of the final models. "No external data." README: audiomentations AddGaussianNoise, AddGaussianSNR, Gain, AddBackgroundNoise and AddShortNoises "based on pre-generated 1 minute samples of pink noise". Parameters not stated.
- Training schedule: cosine annealing with warmup, batch size 28, AdamW weight_decay 0.01, 50 epochs (non-mixup) / 100 epochs (mixup); 4-fold and 5-fold models; monitored clipwise F1, framewise F1 and `F_loss_1`.
- Pseudo-labelling: not stated.
- Inference: 10 TTA "by just adding the same audio sample 10 times in the batch and enabling Spec Augmentation"; threshold 0.3 on `framewise_output` and 0.3 on `clipwise_output` (bird must pass both); voting ensemble of 13 models (4 fold without mixup, 4 fold with mixup, 5 fold without mixup), 4 votes. Runtime not stated.
- Reported effects: single models "generally ranged between 0.585-0.605 on the Public LB"; 3 votes 0.617 public vs 4 votes 0.616 public; 4 votes "0.002 better than the 3 votes model on the private LB"; second pick 9 no-mixup models with 3 votes "0.676 private, 0.613 public LB". README table (13 models, clip/frame thresholds): 4 votes 0.3/0.3: 0.616 / 0.681; 4 votes 0.3/0.5: 0.615 / 0.679; 5 votes 0.3/0.3: 0.609 / 0.679; 5 votes 0.3/0.5: 0.606 / 0.676; 3 votes 0.3/0.3: 0.617 / 0.679; 3 votes 0.3/0.5: 0.614 / 0.679 (public / private).
- What did not work: CV ("My CV didn't match the public LB at all"); primary-removal loss variant abandoned for lack of time, effect not stated.
- Compute: not stated ("running out of time and resources"); README offers an optional GCP VM with one `nvidia-tesla-t4`.

#### 2. Niw (https://www.kaggle.com/competitions/birdsong-recognition/writeups/niw-2nd-place-solution)
- Front end: precomputed mel spectrograms; "n_fft = 892, sr = 21952, hop_length=245, n_mels = 224, len_chack 448(or 224), image_size = 224*448"; 5 s for most models, one model on 2.5 s; fmin/fmax not stated; "Spectrogram worked slightly worse than melspectrograms".
- Model / backbone: "the best was efficientnet-b0, resnet50, densenet121"; "Pre-trained models work better" (source not stated); "Large networks worked slightly worse than small ones".
- Head / pooling: not stated.
- Label handling: manual cleaning, "went through 20 thousand training files and deleted large segments without the target bird"; background birds label 0.3; "Added 265 class nocall, but it didn't help much"; one model trained on only 150 classes.
- Loss: BCEWithLogitsLoss.
- Augmentations: mix 1 to 3 files; raise image to a power "of 0.5 to 3"; slight speed up / slow down; non-bird sounds (rain, noise, conversations); white, pink and band noise; "With a probability of 0.5 lowered the upper frequencies".
- Training schedule: not stated beyond "A small learning rate reduced the rating"; validation only "on validation files similar to the test sample".
- Pseudo-labelling: "predict classes on training files, and train using new labels, but the quality decreased slightly".
- Inference: "Model predictions were squared, averaged, and the root was extracted"; file-level boost "If there was a bird in the segment, I increased the probability of finding it in the entire file"; ensemble of 6 models; thresholds and runtime not stated.
- Reported effects: no numbers; power-mean "slightly increased" vs simple averaging; 6-model ensemble "did not work much better than an ensemble of 3 models"; noise level "increases recall, but reduces precision".
- What did not work: pseudo-labels, 265th nocall class (little help), small LR, large networks, linear spectrograms.
- Compute: "a weak PC" (hence precomputed mels).

#### 3. Is this a Pigeon? (https://www.kaggle.com/competitions/birdsong-recognition/writeups/is-this-a-pigeon-3rd-place-solution)
- Front end: random 5 second crops; 32 kHz resampled wav (README); n_fft, hop, n_mels not stated.
- Model / backbone: resnext50, resnext101, resnest50 (two variants); pretraining not stated (README weight name `resnext101_32x8d_wsl`).
- Head / pooling: not stated.
- Label handling: mixup targets are "the union of the original targets"; crops selected by out-of-fold confidence of the ground-truth class; secondary labels and nocall not stated.
- Loss: not stated.
- Augmentations: Gaussian noise "With a soud to noise ratio up to 0.5"; background noise, random 5 s from the `bird-backgrounds` dataset (bird-free example-test-audio parts plus selected freesound bird detection samples); modified mixup "applied with probability 0.5" with Beta parameter 5; improved cropping.
- Training schedule: 40 epochs (30 with external data), linear scheduler with 0.05 warmup; LR 0.001, batch 64, both halved for resnext101; stratified 5 folds, validated on the first 5 seconds of validation audios.
- Pseudo-labelling: OOF confidence used only to choose crops.
- Inference: zero predictions below T = 0.5; sites 1 and 2: window summed with its two neighbours; site 3: max; keep top n above T, n = 3 for sites 1 and 2, n by audio length for site 3; 4-model blend; runtime not stated.
- Reported effects: resnext50 (external data) 0.606 public -> 0.675 private; resnext101 (external data) 0.606 -> 0.661; resnest50 0.612 -> 0.641; resnest50 with improved crops 0.617 -> 0.620; best submission is "the 5-fold ResNext50 alone".
- What did not work: no reliable validation; both resnest "were overfitting to public LB".
- Compute: resnext101 fits "a single 2080Ti" at halved batch.

#### 4. [DimaBert]UsuSani (https://www.kaggle.com/competitions/birdsong-recognition/writeups/dimabert-ususani-4-th-place-solution)
- Front end: resampled to 32 000 Hz, normalized; Logmels; 3 channels = Logmel, 1st-order delta, 2nd-order delta ("It worked the best"); RMS trimming; window/hop/n_mels/clip length not stated in writeup.
- Model / backbone: EfficientNet B3, B4, B5 "pretrained on noisy student".
- Head / pooling: "2 Layer Dropout->Liner->Relu works the best"; Multi-Sample Dropout.
- Label handling: `secondary_labels` added for training; nocall not stated.
- Loss: `BCEwithLogits`.
- Augmentations: gain; background noise "very and less loud" (ESC-50 + 5 s clips from example audio); LowFrequency cutoff; mixup adding audios and taking max of targets.
- Training schedule: Adam, ReduceLROnPlateau, cross-validation (5 folds), early stopping and scheduling by MaP; tracked loss, MaP, F1 at 0.5 and best threshold on example audio and on the validation fold; external xeno-canto A-M and N-Z for most models.
- Pseudo-labelling: not stated.
- Inference: 3 best checkpoints per fold by `f1_test_median`, weights averaged ("some kind of SWA"); 5 folds blended; final blend 4 best experiments with external data + 3 without. Runtime not stated.
- Reported effects: augmentations "boosted performance (~2%)"; example-audio score "correlates well with LB till 0.607 point"; 14 experiments (70 models): 0.623 public / 0.669 private; 7 selected experiments: 0.624 public / 0.67 private.
- What did not work: time and frequency encoding; loudness and spectral centroid features; SeResnexts "did not work at all"; ddanevskyi's Freesound model "worked worse".
- Compute: not stated (PyTorch + Catalyst).

#### 5. The Birds by Alfred Hitchcock (https://www.kaggle.com/competitions/birdsong-recognition/writeups/the-birds-by-alfred-hitchcock-5th-place-solution)
- Front end: PANNs trained "on 12 and 15 second clips (128 mels)"; SED training on 10-30 s clips found better than 5 s; inference on 5 s; resampling `kaiser_fast` or `kaiser_best`; other parameters not stated.
- Model / backbone: PANNs resnet38 and cnn14 (Cnn14_DecisionLevelAtt), plus "few effnets"; EffNet B4 with attention head failed.
- Head / pooling: attention decision head; "avg/map pooling head" used for free segmentation.
- Label handling: label smoothing 0.2; energy-based soft (sampling) and hard (threshold) cuts; model-extracted soft or hard binarized labels for primary; label smoothing for secondary; "Adding separate nocall class didn't work".
- Loss: not stated.
- Augmentations: backgrounds (external data thread), pink and brown noise, pitch shift, low pass filtering, spec augments (time and frequency masking); mixup on the PANNs models.
- Training schedule: default CV split monitored with primary+secondary F1; custom validation of 6 external records + 2 example audios ("500-800 clips"), split into 50%, 60%, 80% nocall test sets; F1 `average="samples"`.
- Pseudo-labelling: model-derived segmentation used as soft or hard labels.
- Inference: plain 5 s classification, "no sophisticated postprocessing"; thresholds 0.3 and 0.4 (two submissions); all models "in 20 mins with `kaiser_fast`" and "around one hour with `kaiser_best`".
- Reported effects: no numbers per technique; "670+ private score submissions from two weeks ago".
- What did not work: separate nocall class; batch norm statistics from the two test examples; EffNet attention (receptive field "630 compared to 200 or so").
- Compute: not stated.

#### 6. Deepでポン🎶 (https://www.kaggle.com/competitions/birdsong-recognition/writeups/deep-6th-place-solution-and-some-thoughts)
- Front end: stage 1 random 30 s chunks; stages 2-3 random 20 s training chunks, 30 s validation; 3-channel input "[normal logmel, PCEN, `librosa.power_to_db(melspec ** 1.5)`]"; n_fft/hop/n_mels not stated.
- Model / backbone: stage 1 PANNs model (pretraining not stated); stages 2-3 SED with ResNeSt50 encoder; stage 3 also EfficientNet-B0.
- Head / pooling: PANNs attention pooling (`torch.clamp` -> `torch.tanh`) plus max pooling over `framewise_output`.
- Label handling: `secondary_labels` used; missing labels added from OOF where a non-primary species exceeds 0.9 on files without secondary labels; stage 3 corrected chunk labels: threshold OOF framewise output (0.3 - 0.7), max over time, `logical_and` with given labels.
- Loss: `loss = 1.0 * loss_att + 0.5 * loss_max` (BCE); FocalLoss for EfficientNet-B0 in stage 3.
- Augmentations: `NoiseInjection` (max noise amplitude 0.04), `PitchShift` (max pitch level 3), `RandomVolume` (max db level 4), on raw waveform.
- Training schedule: Adam + CosineAnnealing, 55 epochs (stage 1), 75 epochs (stages 2-3); 5 folds for OOF; final models on whole dataset with EMA.
- Pseudo-labelling: 3-stage label correction above; "noisy student training" did not work.
- Inference: SED-style; larger PERIOD better; ensemble of 11 EMA models trained on whole / whole extended dataset with different label thresholds. Runtime not stated.
- Reported effects: stage 1 "around 0.575 - 0.578"; stage 2 "around 0.60"; stage 3 "around 0.61x score on public LB"; extended dataset did not improve public LB alone but "bumped up the score" in the ensemble.
- What did not work: mixup; calltype classification (781 class); noisy student; larger EfficientNets (b1, b2, b3...); ResNeSt + FocalLoss.
- Compute: not stated (20 s chunk "because of the GPU memory size limitation").

#### 7. [CP-JKU] Three Geese and a GAN (https://www.kaggle.com/competitions/birdsong-recognition/writeups/cp-jku-three-geese-and-a-gan-7th-place-solution-wr)
- Front end: 30-second snippets; stereo downmixed to mono with random channel weights; other parameters not stated in this post.
- Model / backbone: Jan's BirdCLEF 2018 SED model with predictor replaced by "a pretrained CNN from Qiuqiang Kong's PANN repository".
- Head / pooling: not stated in this post.
- Label handling: BCE "against all labeled foreground and background species".
- Loss: binary cross-entropy.
- Augmentations: random downmix weights; bird-free background noise from Chernobyl BiVA and BirdVox-full-night.
- Training schedule: not stated; data = official train + Rohan Rao's xeno-canto crawls.
- Pseudo-labelling: not stated.
- Inference: two-stage, species set from 20-second windows at threshold 0.5, then those species searched in 5-second windows at threshold 0.3.
- Reported effects: not stated in this post.
- What did not work: not stated in this post.
- Compute: not stated. (Detail lives in follow-up posts and slides not captured.)

#### 8. 这也太难了吧 (https://www.kaggle.com/competitions/birdsong-recognition/writeups/8th-place-solution)
- Front end: logmel; "MelSpectrogram-> ToDB -> Normalize -> Resize"; random 5 s crops; image sizes 256x512, 320x768, 224x512; resampled train data from @ttahara.
- Model / backbone: Resnest50d, Regnety_040; pretraining not stated.
- Head / pooling: not stated.
- Label handling: secondary labels used (record-wise F1 up, clip-wise F1 down); secondary-label files adjusted by SED pseudo strong labels; mixed clips get OR of labels.
- Loss: not stated.
- Augmentations: GaussianNoise, BackgroundNoise, Shift, Drop, Clipping; mix sound `sound1*uniform(0.8,1.2)+sound2*uniform(0.8,1.2)+sound3*uniform(0.8,1.2)` from audios with no secondary labels.
- Training schedule: 80 epochs ("40 epochs ... score is varying a lot"); 5 folds / 4 folds; record-wise F1 CV mimicking site_3. External data from @rohanrao.
- Pseudo-labelling: SED models on 10 s clips predicting whole audios; "too many false positives", used only to fix secondary-label audios.
- Inference: TTA with two shifted versions at half hop length ("no difference"); ensemble 5fold resnest50d(256x512) + 5fold resnest50d(320x768) + 4fold regnety_040 (224x512).
- Reported effects: "Single fold Score: 0.654/0.591/CV 0.75" (column order likely private/public/CV, UNVERIFIED).
- What did not work: simulated nocall binary classifier ("nearly all positive"); fine-tuning on mp3-compressed audio (public up, private not); mixup; more mel bins (CV up, LB down).
- Compute: not stated.

#### 9. Dee is a BIRD (https://www.kaggle.com/competitions/birdsong-recognition/writeups/dee-is-a-bird-9th-place-solution)
- Front end: "5 seconds of audio clips (501, 64)"; augmentations at waveform and mel level; other parameters not stated.
- Model / backbone: EfficientNet-B4 (Noisy Student), 2x EfficientNet-B7 (Noisy Student); CNN -> GRU -> attention.
- Head / pooling: attention layer; for the ensemble, attention removed and retrained on features from the 3 models.
- Label handling: pre-training on primary labels, fine-tuning with secondary labels; hand-labelled no-calls in gt_birdclef2020 validation data.
- Loss: BCELoss.
- Augmentations: Gaussian noise, SpecAug; "No mixup".
- Training schedule: AdamW with cosine anneal; batch 32 (B4), 8 (B7); original and extended datasets; folds not stated.
- Pseudo-labelling: not stated.
- Inference: retrained-attention ensemble; thresholds, TTA, runtime not stated.
- Reported effects: not stated.
- What did not work: not stated (LSTM and Transformer temporal models tried, outcome not stated).
- Compute: "single GPU".

#### 10. Barázdabillegető (https://www.kaggle.com/competitions/birdsong-recognition/writeups/bar-zdabilleget-10th-place-solution)
- Front end: resampled to 32 kHz; first 2 minutes of each recording split into 10 s chunks (.npy); 128 mel bins, mean/std standardised; spectrograms computed on GPU.
- Model / backbone: "slightly modified CNN14" (PANNs); ResNet38, Cnn14_DecisionLevelAtt, ImageNet ResNet50 gave "mixed results".
- Head / pooling: not stated.
- Label handling: multi-class mixing of 1-2-3 birds; separate nocall classifier did not work.
- Loss: not stated.
- Augmentations: additive only: freefield1010, warblrb10k, BirdVox-DCASE-20k, Museum für Naturkunde Berlin animal sounds; add same-class chunks.
- Training schedule: 4-fold CV "stratified on the author"; early stopping on XC validation and BirdCLEF validation; extended dataset.
- Pseudo-labelling: OOF secondary-to-primary improvement did not work.
- Inference: blend; late threshold tweaks ("increasing the thresholds of west coast birds, reducing the thresholds for common birds").
- Reported effects: first blend 0.570 public, which was already 0.649 private; threshold tweaks raised public but "did not improve nor hurt the private score". LB probing: White-crowned Sparrow alone "0.1 LB Score", Red Crossbill "0.000".
- What did not work: secondary labels via OOF; nocall classifier; bird-frequency prior; blending normalized and unnormalized models; mixup; more than 128 mel bins.
- Compute: Tesla T4, "3-8 hours" per model; V100 rented for final models.

### Per-writeup technique blocks (rank > 10)

#### 13. TMZ (https://www.kaggle.com/competitions/birdsong-recognition/writeups/tmz-13th-place-digest)
- Front end: torchaudio MEL spectrograms with different settings; GPU-side processing.
- Model / head: EfficientNet B1, B2, SEReseXt26, ResneSt50, optional GRU (TALNet), attention or max pooling SED; one 1D model (DensetNet1D).
- Label handling / data: 265th "nobird" class in some models; duration outliers removed; Vopani xeno-canto data; freefield1010 10 s distractor slices.
- Augmentations: pink/white noise, time roll, volume gain, PitchShift, bandpass lowcut (1kHz-2.5kHz) / highcut (10kHz-15kHz), background noise mixup, 2 to 3 bird mixup, frequency/time masking, color jitter.
- Pseudo-labelling: stage 1 OOF ensemble picks "hot" 5 s slices; stage 2 trains on them: public LB 0.582 -> 0.596.
- Inference: 8 to 10 models, union with per-model thresholds tuned on public LB; nobird majority vote forces nocall; "around 1h30".
- What did not work: Wavegram + MEL model; 3x2 grid spectrogram.
- Not stated: loss, schedule, compute.

#### 17. 甜过初恋 (https://www.kaggle.com/competitions/birdsong-recognition/writeups/17th-place-solution-file-level-post-process)
- Front end: log mel, sr 32000, fmin 20, fmax sr//2, 128 channels, n_fft 2048, hop 512; random 5 s clips kept only if SNR > 1e-3.
- Model / head: custom 9-layer CNN (freq avg pool then time max pool, SE blocks, pixel shuffle); CRNN with 2-layer BiGRU; CNN + 8-head Transformer encoder.
- Label handling: label smooth 0.05; balance sampler up to 150 samples per bird.
- Loss / schedule: BCEWithLogitsLoss; Adam lr 1e-3; CosineAnnealingLR Tmax 10; stratified 5 fold on ebird_code.
- Augmentations: mixup on LogMelSpec Beta(8.0, 8.0) (Beta(0.4, 0.4) and (1.0, 1.0) raise TP but "much more FalsePositive"); up to 4 noises extracted from training samples.
- Inference: file-level thresholds: start thr_median, thr_high for confident, a bird above thr_high anywhere lowers that bird to thr_low across the file (values not stated).
- Not stated: pseudo-labelling, LB effects, compute.

#### 18. Birdcall of Duty (https://www.kaggle.com/competitions/birdsong-recognition/writeups/birdcall-of-duty-18th-place-solution-efficientnet-)
- Front end: 32 kHz; first or last 5 s of clips; log mel clipped to 300 Hz - 16 kHz; images 240x480 (b1), 260x520 (b2), 300x600 (b3); nfft 1048 with height resize.
- Model / head: efficientnet_pytorch pretrained EfficientNet B1-B3; PANNs attention head "led to severe overfitting".
- Label handling: 265th nocall class from freefield1010; secondary-label loss mask; class weights inverse to frequency, nocall weight 1.
- Loss / schedule: BCE; Adam, cosine, 60 epochs, last-epoch weights.
- Augmentations: test-audio noise merged with smooth transitions; up to 3-clip mixing with max target; time/pitch variation via read length (e.g. 5.2 s) and declared sampling rate (e.g. 0.9*32 kHz).
- Inference: threshold 0.7 chosen by CV; best single EfficientNet.
- Reported effects: nocall data and class "probably the most important single improvement"; synthetic CV (46% multi-bird, 54% nocall clips) correlated with public and private LB.
- What did not work: dice loss ("very strong overfitting"); PANNs attention head.
- Not stated: pseudo-labelling, compute.

#### 21. HOPE (https://www.kaggle.com/competitions/birdsong-recognition/writeups/hope-21st-place-write-up-stack-up)
- Front end: wav at 16k sample rate; stage 1 on 5 s random clips; stage 3 on 1 s clips concatenated to 5 s.
- Model: Cnn14_16k, resnest50d, efficientnet-03, -04, -05.
- Label handling / pseudo-labelling: stage 1 5-fold "0.65+ AMP"; 1 s clips kept where predicted code equals label and prob >= 0.5 (612K clips); 103k 1 s noise clips via PANN Cnn14_16k AudioSet tags and stage-1 prob < 0.4; some folds North America birds only.
- Augmentations: stack-up of 1 to 5 shuffled batch items with clamped summed labels; 20% noise / 80% call sampling; AddGaussianNoise p 0.3, AddGaussianSNR p 0.3, AddBackgroundNoise p 0.5, Normalize p 0.2, Gain p 0.2.
- Inference: simple average of 5 models, threshold 0.5.
- Reported effects: CV row_f1 "0.94+" -> LB 0.533 public, 0.632 private (364th -> 21st per writeup).
- Not stated: loss, schedule, what did not work, compute (Colab drive space mentioned).

#### 33. adityasinha (https://www.kaggle.com/competitions/birdsong-recognition/writeups/adityasinha-33rd-place-solution)
- Front end: three Melspectrograms with window sizes 1024, 1536, 2048 stacked as 3 channels.
- Model: single-fold Resnest50 as in public kernel.
- Label handling: nocall segments from example_test_audio and BIRDCLEF 2020 used as noise and as extra nocall class.
- Inference: as public kernel, threshold 0.5.
- Reported effects: local CV of random validation clips matched private LB (no numbers).
- Not stated: loss, augmentation parameters, schedule, pseudo-labelling, what did not work, compute.

#### 36. Oriental Honey-buzzard 🐦 (https://www.kaggle.com/competitions/birdsong-recognition/writeups/oriental-honey-buzzard-36th-place-solution)
- Front end: LogMel; event-aware extraction of signal parts by a naive algorithm.
- Model / head: multitask model with two heads (primary, background); binary ResNet18 call/nocall model.
- Label handling / pseudo-labelling: Step1 primary only, Step2 primary + background, Step3 pseudo soft labels from background predictions.
- Augmentations: LogMel mixup in the power domain then re-log, labels as union.
- Reported effects: step 3 "+0.004 in public and 0.006 in private"; binary model "slightly improved" public, "big improvement in privateLB".
- Not stated: sample rate, loss, schedule, thresholds, what did not work, compute.

#### 39. Colibri (https://www.kaggle.com/competitions/birdsong-recognition/writeups/colibri-39th-place-solution-top1-at-public)
- Front end: mel 1-8 kHz with 128 mels (test appears 16 kHz upsampled); training on 20 and 40 s segments, inference on entire files; output stride ~0.3 s.
- Model / head: ResNeXt50, frequency collapsed, multi-head self-attention over the sequence, logsumexp pooling to global and 5 s predictions.
- Label handling: secondary labels with 0.1 contribution; loss on global labels; external data "images beyond 100 examples".
- Loss: focal loss corrected for soft labels.
- Augmentations: MixUp, white noise, test noise (signal times exponential random variable lambda 0.25 limited to [0.1,1]), stretch, temporal dropout.
- Inference: global predictions above threshold, top3 or top4; 5 s chunks above a threshold relative to their average, restricted to global set; add bird if both neighbours predict it ("0.001+ boost"); ~15 submissions total.
- Reported effects: CV ~0.80 (20 s) and ~0.83 (40 s) but model "predicts nearly nothing" on test examples; best single 0.622/0.588 private/public; ensemble public 0.628, private 0.622.
- Not stated: schedule, compute.

#### 43. https://youtu.be/C8VeYWRBBZY (https://www.kaggle.com/competitions/birdsong-recognition/writeups/https-youtu-be-c8veywrbbzy-43rd-place-solution)
- Front end: random 5 s clips, zero-padded if shorter; log-mel or PCEN; high `fmin`; varied n_mels and image sizes; silences >= 4 s below the 99.9th quantile removed.
- Model: ImageNet-pretrained EfficientNet-B1, 2x B2, B3, Resnest50, 2x Inceptionv4, SE-Resnext; different heads and dropouts.
- Label handling: secondary labels not used.
- Loss: BinaryCrossEntropyWithLogits; some label smoothing.
- Augmentations: pink noise, up to 3 soundscapes, random Butterworth (lowpass/highpass/bandpass/bandstop), Cutout, ColorJitter, chipmunk/insect noise, mixup on some models.
- Training: full 100% training data, trained past validation optimum, early stopping by intuition and LB.
- Inference: ONNX conversion for speed; square, mean, square root blending.
- What did not work: ArcFace, custom row-wise micro F1 loss, MultiLabelSoftMarginLoss, Freesound2019 CNN, removing top-k losses, Freesound non-bird and NIPS 2013 external data.
- Compute: 2x1080Ti (HOSTKEY grant).

#### 52. yuvaramsingh (https://www.kaggle.com/competitions/birdsong-recognition/writeups/yuvaramsingh-my-solution-for-my-first-medal-silver)
- Model / head: Resnet18 feature extractor, SED (not PANN), multi instance learning, Adaptive Auto pooling.
- Augmentations: 20 s extracts mixed with other random samples; low pass filter; background noise from provided audio.
- Inference: ensemble of two best models from different folds; threshold 0.30; unselected best 0.626.
- What did not work / regrets: ignored external data; never moved beyond Resnet18.
- Not stated: front end parameters, loss, schedule, compute.

#### 101. В питере - пить (https://www.kaggle.com/competitions/birdsong-recognition/writeups/101st-place-solution-top-8)
- Front end: precomputed spectrograms (effnetb3 fastai baseline 0.554).
- Model: EfficientNetB1, ResNest50 (best, head from @hidehisaarai1213), MobileNetV2, SED effnetb0, EfficientNetB3 noisy student; final ResNest50 + MobileNetV2 ensemble.
- Label handling: secondary labels: "0.7x" validation micro, 0.569 public, 0.616 private; 265-class nocall decreased public and private.
- Augmentations: Gaussian, pink, background noise.
- What did not work: SED, 265 classes, denoising test set, F1Loss, FocalLoss.
- Not stated: loss, schedule, thresholds, compute.

#### 165. Takamichi Toda (https://www.kaggle.com/competitions/birdsong-recognition/writeups/takamichi-toda-167-place-solution)
- Model / head: DenseNet201 (ImageNet), code shows densenet161 features, mean over frequency, two Conv1d (2208 -> N_LABEL) with softmax attention over time (arXiv 1908.02876).
- Loss / schedule: BCE; 5-fold CV; Adam lr 1e-3, 55 epochs, batch 64; CosineAnnealingWarmRestarts T=10; SWA.
- Augmentations: Adjust Gamma, SpecAugment frequency, MixUp.
- What did not work: denoise, PANNs nocall prediction, Transformer, WaveNet, secondary_labels, threshold optimization, Focal Loss, CutMix, label smoothing, SpecAugment time, layer-wise LR, Multi Sample Dropout.
- Not stated: front end parameters, pseudo-labelling, thresholds, compute.

Blocks / writeups found: 21 / 21. Forum topics 183265 (solution collection) and 183216 (public-weights remark) are not counted as writeups.

### Repos, papers and external links
- 1st, Ryan Wong: https://github.com/ryanwongsa/kaggle-birdsong-recognition ; inference https://www.kaggle.com/taggatle/cornell-birdcall-identification-1st-place-solution ; training example https://www.kaggle.com/taggatle/example-training-notebook ; README adds pink-noise generator https://www.kaggle.com/taggatle/noise-generator , weights https://www.kaggle.com/taggatle/birdsongdetectionfinalsubmission1 , PANNs https://arxiv.org/abs/1912.10211 ; SED notebook https://www.kaggle.com/hidehisaarai1213/introduction-to-sound-event-detection
- 2nd, Niw: https://github.com/vlomme/Birdcall-Identification-competition ; datasets https://www.kaggle.com/vlomme/my-birdcall-datasets ; notebook https://www.kaggle.com/vlomme/surfin-bird-2nd-place
- 3rd, Is this a Pigeon?: https://github.com/TheoViel/kaggle_birdcall_identification ; backgrounds https://www.kaggle.com/theoviel/bird-backgrounds ; inference https://www.kaggle.com/theoviel/inference-theo?scriptVersionId=42527667 ; training https://www.kaggle.com/theoviel/training-theo-3
- 4th, [DimaBert]UsuSani: notebook https://www.kaggle.com/vladimirsydor/4-th-place-solution-inference-and-training-tips?scriptVersionId=42796948 ; xeno-canto extended https://www.kaggle.com/rohanrao/xeno-canto-bird-recordings-extended-a-m and https://www.kaggle.com/rohanrao/xeno-canto-bird-recordings-extended-n-z ; backgrounds https://www.kaggle.com/vladimirsydor/cornelli-background-noises , https://www.kaggle.com/mmoreaux/environmental-sound-classification-50 ; Multi-Sample Dropout https://arxiv.org/pdf/1905.09788.pdf ; https://github.com/rwightman/gen-efficientnet-pytorch ; https://github.com/ex4sperans/freesound-classification ; Freesound 2019 https://www.kaggle.com/c/freesound-audio-tagging-2019/discussion/97926 ; Catalyst https://catalyst-team.github.io/catalyst/
- 5th, The Birds by Alfred Hitchcock: extra validation records https://www.kaggle.com/c/birdsong-recognition/discussion/158877#911336
- 6th, Deepでポン🎶: https://github.com/koukyo1994/kaggle-birdcall-6th-place ; extended dataset thread https://www.kaggle.com/c/birdsong-recognition/discussion/159970 ; att+max pooling https://www.kaggle.com/c/birdsong-recognition/discussion/167611 ; multi-input channels https://www.kaggle.com/c/birdsong-recognition/discussion/170959 ; https://github.com/koukyo1994/streamlit-audio ; https://github.com/fkubota/spectrogram-tree
- 7th, [CP-JKU]: https://github.com/f0k/kagglebirds2020 ; https://github.com/f0k/birdclef2018 ; https://github.com/qiuqiangkong/audioset_tagging_cnn ; Chernobyl BiVA https://doi.org/10.5285/be5639e9-75e9-4aa3-afdd-65ba80352591 ; BirdVox-full-night https://zenodo.org/record/1205569 ; slides https://docs.google.com/presentation/d/10m0W13sJozYmfWPcPlaBg1j-MOW7p6w_-Tp3pG5KGE0/edit?usp=sharing
- 13th, TMZ: TALNet https://github.com/srvk/TALNet
- 17th, 甜过初恋: https://github.com/xins-yao/Kaggle_Birdcall_17th_solution
- 21st, HOPE: noise clips https://www.kaggle.com/gopidurgaprasad/birdsong-stage1-1sec-sudo-noise ; CV set https://www.kaggle.com/gopidurgaprasad/birdsong-stage3-cv ; metric notebook https://www.kaggle.com/shonenkov/competition-metrics ; North America set https://www.kaggle.com/seshurajup/birdsong-north-america-set-stage-3 ; inference https://www.kaggle.com/gopidurgaprasad/birdcall-stage3-final
- 39th, Colibri: kernel https://www.kaggle.com/iafoss/cornell-birdcall ; backgrounds https://www.kaggle.com/theoviel/bird-backgrounds
- 43rd: BirdCLEF paper http://ceur-ws.org/Vol-2125/paper_140.pdf ; PCEN http://www.justinsalamon.com/uploads/4/3/9/4/4394963/lostanlen_pcen_spl2018.pdf ; EfficientNet https://arxiv.org/abs/1905.11946 ; ResNeSt https://arxiv.org/abs/2004.08955 ; Inception-v4 https://arxiv.org/abs/1602.07261 ; SENet https://arxiv.org/abs/1709.01507
- 52nd, yuvaramsingh: Adaptive pooling https://arxiv.org/pdf/1804.10070.pdf ; https://github.com/yuvaramsingh94/Cornell-Birdcall-Identification-kaggle-solution
- 165th, Takamichi Toda: https://arxiv.org/pdf/1908.02876.pdf ; https://github.com/trtd56/Birdcall ; blog (Japanese) https://www.ai-shift.co.jp/techblog/1271
- Forum (not writeups): https://www.kaggle.com/competitions/birdsong-recognition/discussion/183265 ; https://www.kaggle.com/competitions/birdsong-recognition/discussion/183216


## Rainforest Connection Species Audio Detection (`rfcx-species-audio-detection`)

### Facts
- Opened 2020-11-17; final submission deadline 2021-02-17 23:59 UTC; entry and team-merger deadline 2021-02-10 (API, Timeline page).
- Teams: 1143 (API totalTeams).
- Prize: USD 15,000 total (API). Leaderboard prizes 1st $5,000, 2nd $4,000, 3rd $3,000, plus three $1,000 "TPU Star" prizes judged by Google experts on forum/notebook contributions and quality of public TPU notebooks (Prizes page).
- Task: "predicting the species present in each test audio file"; 24 species (`s0` to `s23`); "The predictions are to be done at the audio file level, i.e., no start/end timestamps are required" (Evaluation page).
- Metric: "**label-weighted** **label-ranking average precision**" (API name "Weighted Label Ranking Average Precision"), "a generalization of the mean reciprocal rank measure for the case where there can be multiple true labels per test item". "Label-weighted" means "the overall score is the average over all the *labels* in the test set, where each label receives equal weight", i.e. "each test observation is weighted by the number of ground truth labels found in the observation" (Evaluation page). Because the metric ranks labels within a row, several writeups (9th, 11th) treat it as roughly a row-wise AUC, which is why per-class calibration to the test prior matters.
- Submission: CSV with header `recording_id,s0,...,s23`, one probability per species per test recording (Evaluation page).
- Data: train and test audio files (also TFRecords with 16-bit PCM `audio_wav`). Training labels come in two files: `train_tp.csv` ("training data of _true positive_ species labels, with corresponding time localization") and `train_fp.csv` ("training data of _false positives_ species labels, with corresponding time localization"); columns `recording_id, species_id, songtype_id, t_min, f_min, t_max, f_max` (TFRecords add `is_tp`). "the time localization is not part of the test predictions" (Data page). File counts and sizes are not stated on the Data page; writeups state recordings are 60 s (1st, 5th) and that `train_tp.csv` "has only around 1.3k recording ids" (3rd) or "~1.2k labels" (13th).
- Comp-specific label situation (from writeups, not the Data page): training labels are sparse/partial (most of each 60 s file is unlabeled), and FP rows are confirmed negatives only for their own time/frequency box. Test labels were produced differently: 1st place says "the training data was substantially differently labeled compared to the test data". Two species have two song types, so many teams used 26 classes (4th, 6th, 11th).
- External data and hand labels: 3rd place cites forum thread 197735 stating "using hand-labeled species was allowed"; 6th place notes "Kaggle effectively allowed hand labeling" and that external data did not have to be disclosed during the competition. (Writeups; no Rules page text in facts file.)
- CSV submission (no Code Requirements page).
- Daily submissions cap: 5 (API).

### Final private leaderboard, top 10
| Rank | Team | Private | Public rank | Writeup |
|---|---|---|---|---|
| 1 | Watercooled | 0.98189 | 1 | yes (220563) |
| 2 | Selim Seferbekov | 0.97831 | 2 | yes (220760) |
| 3 | SidChin | 0.97665 | 3 | yes (220522) |
| 4 | Hot Pursuit | 0.97166 | 4 | yes (220342) |
| 5 | birdcall revenge | 0.96879 | 7 | yes (220432) |
| 6 | Tropic Thunder | 0.96839 | 6 | yes (220446) |
| 7 | Beluga & Peter | 0.96762 | 5 | yes (220443) |
| 8 | SHINO | 0.96617 | 9 | yes (220803) |
| 9 | Chris Deotte | 0.96306 | 8 | yes (220389) |
| 10 | RNA | 0.95827 | 10 | yes (220319) |

Almost no shake-up at the top: ranks 1 to 4, 6 and 10 kept their public rank exactly; 5th was 7th on public and 7th was 5th on public, the largest move in the top 10 is two places. Further down it is looser (12th was 21st on public). Note the 4th-place title says "5th public LB", while the API public-rank column says 4.

### Writeups found
23 LB-linked writeups found, plus 3 extra forum posts (220981, 220458, 220339), all read.

| Rank | Team | URL | Key idea (one line) |
|---|---|---|---|
| 1 | Watercooled | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/watercooled-1st-place-solution | Masked-loss "hard label" CNNs on TP/FP boxes, noisy-student "weak label" 60 s models on sampled pseudo labels, per-species prior scaling from LB probing and host paper |
| 2 | Selim Seferbekov | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/selim-seferbekov-2nd-place-solution | Masked BCE bootstrap, then 4 to 10 rounds of soft pseudo labelling with TP/FP resampled at p=0.5; frequency CoordConv channel; Rexnet + EffNet |
| 3 | SidChin | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/sidchin-3rd-place-solution | Hand-relabelled all of train_tp (plus some train_fp and a Dryad frog set), BCE + negative-only Lsoft for noisy rows, heavy augmentation, species 3 threshold |
| 4 | Hot Pursuit | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/hot-pursuit-4th-place-solution-5th-public-lb | SED + classifiers on SED-framewise pseudo labels, class balancing multipliers for s3/s18, single-class segmentation "polish" |
| 5 | birdcall revenge | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/birdcall-revenge-5th-place-solution-training-strat | 3-stage SED ResNet18: loss only on labelled frames (TP=1, FP=-1), team-ensemble re-labelling |
| 6 | Tropic Thunder | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/tropic-thunder-6-solution-tropic-thunder-no-hand-l | Per-class fixed time/frequency crops of linear spectrogram, NaN-masked focal loss, "Mixover", no hand labels, built in 7 days |
| 7 | Beluga & Peter | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/beluga-peter-7th-place-solution-beluga-peter | Large manual relabelling via custom annotation app, PANN cnn14 + SED-head CNNs, 80+ model ensemble |
| 8 | SHINO | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/shino-8th-place-solution | Hand-labelled 5 s chunks (2428 clips), PANNs Dense161 SED, 15-model ensemble with focal-type losses |
| 9 | Chris Deotte | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/chris-deotte-9th-place-post-process-lb-0-926-to-lb | Post-processing: per-species odds scaling to the test prior takes private 0.926 to 0.963 |
| 10 | RNA | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/rna-10th-place-solution-agnostic-loss-for-semi-sup | "Agnostic loss" (unlabelled classes excluded), iterative thresholded pseudo labels, ResNeSt |
| 11 | CPMP | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/cpmp-11th-place-the-0-931-magic-explained-image-cl | "The 0.931 Magic": classify each TP/FP time/frequency crop with masked BCE, frequency positional gradient |
| 13 | Ryan Epp | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/ryan-epp-13th-place-solution-mean-co-teachers-and- | Mean teacher, co-teaching on pseudo labels, heavy mixup; ~90 model geometric mean |
| 14 | Is species id your target? | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/is-species-id-your-target-14th-place-solution-bina | Single binary B0 classifier on per-species frequency x time crops |
| 16 | かえる&Hiraiwa&修論 | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/hiraiwa-17th-place-solution | Annotated-crop image classifiers (EffNet B0 to B5) stacked, plus rank-averaged SED models (title says 17th) |
| 18 | (blank team name) | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/completed-rank-19th-solution-in-13-days-lb-0-937-0 | Sliding-window conv classifier on TP+FP, PCEN-denoised log mel, built in 13 days (title says 19th) |
| 21 | Vasiliy Kotov | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/vasiliy-kotov-21st-place-solution-fp-co-teaching-w | Frequency-band filtering/mixup augmentations, FP co-teaching with extra high-loss term |
| 23 | Some Team Name | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/some-team-name-23rd-place-solution-supervised-cont | Supervised contrastive pretraining, non-overlap time cutmix, MixStyle domain generalization |
| 25 | Random_prediction | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/random-prediction-s3-class-postprocessing-0-008-on | s3 class scaled 1.5x (+0.008 private) |
| 27 | Miguel Pinto | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/miguel-pinto-27th-place-simple-solution-0-932-publ | Simple DenseNet121 + fastai head, dl_pipeline library, predict on narrow crops |
| 32 | YoonSoo | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/yoonsoo-32nd-place-solution-what-worked-for-me | 24 frequency crops per clip, LSoft for unknown labels, iterative pseudo training, LSEP loss |
| 33 | Exodia | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/exodia-33rd-place-solution-sed-model | SED EffNet-B3 with LR 0.15 SGD, 60/9 s crops |
| 38 | Victor Zaguskin | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/victor-zaguskin-38-place-writeup-image-classificat | Kaggle TPU EffNet with masked FP loss; s3 x2.5 and s7 x2 trick |
| 43 | 光速の寄せ | https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/43rd-place-solution | Very high-resolution mel (850 bins), framewise moving-average post-processing, teacher-student |
| 6 | Tropic Thunder (second post, amezet) | https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220981 | Journey by submissions, SED baseline 0.91760 public / 0.92270 private, backbone diversity from timm, two ensembling schemes, GPU list |
| n/a | kingeee22 (team with cl2ev1, bronze) | https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220458 | Personal "first medal" post, finished 3 places above public LB; no technical content |
| n/a | kmldas (compilation) | https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220339 | Index of top-50 writeup and code links (ranks 1 to 43), maps each rank to the poster handle |

### Decision log, 1st place (Watercooled)
| Step | Kind | What | Quote from writeup (verbatim, short) | CV / LB numbers |
|---|---|---|---|---|
| 1 | Observation | Train and test labelled differently, train labels sparse | "the training data was substantially differently labeled compared to the test data and the training labels were sparse" | not stated |
| 2 | Experiment | Tried proxy CVs: top-3 predictions as TPs for LWLRAP, masked AUC on known segments | "treating all top 3 predicted labels as TPs when calculating the LWLRAP" | "no good correlation that we could find to the public LB" |
| 3 | Decision | Use public LB as the only validation signal | "we had to fully rely on public LB as feedback for choosing our models and submissions" | not stated |
| 4 | Hypothesis | Unlabelled time regions carry no information; mask them out of the loss | "For all other segments (which is actually the majority) the loss is ignored" | not stated |
| 5 | Evidence | Hand labels added for some models; species 18 TP labels especially | "adding TP labels for species 18 gave a substantial boost to LB score" | not stated |
| 6 | Experiment | Second stage fills masked parts with stage-1 pseudo predictions, weight 0.5, scaled like test preds | "we scaled the pseudo predictions in the same way we scale test predictions" | not stated |
| 7 | Decision | Weak-label 60 s models trained noisy-student style, sampling pseudo labels from a pool of hard-label models | "randomly sample one each time in the dataloader" | not stated |
| 8 | Observation | Test label distribution differs strongly from train; uncertain predictions miscalibrated | "the test distribution of the target labels is substantially different to the provided train labels" | not stated |
| 9 | Decision | Per-species linear or power scaling fit to an LB-probed test distribution (consistent with host paper), avg 3 labels per row, then a top-X row-count refinement | "by probing the public leaderboard we extracted a test label distribution which was aligning well with a previous research paper from the hosts" | final private 0.98189 (API) |
| 10 | Evidence | Object detection on the boxes tried and dropped; raw-wave models weak | "reaching >0.7 LWLRAP on full 60 second recordings" | ">0.7" LWLRAP in a simple CV; "close to 2,000 experiments" |

**Pipeline summary (1st).** Two model families blended (blend graphic not reproduced in text). Hard-label models: EfficientNet backbone on a log-spectrogram "of variable time length", pooling restricted to mean over the frequency axis so output is 24 species channels by time, mapped onto TP (1) / FP (0) boxes with BCE evaluated "**only** for the parts with provided labels". Weak-label models: full 60 s log-spectrogram, backbones efnetb0, efnetb3, seresnext26, mobilenetv2_120d, trained on full data with several seeds, targets = original labels plus hand labels (weight 1, only TPs and FPs spanning 60 s) plus pseudo labels (weight 0.3 to 0.5) randomly sampled per epoch from a pool of stage-1 hard-label models. Mel transform and mixup / coarse dropout done on GPU via torchlibrosa; sample rate and mel parameters not stated. Augmentation: mixup (lambda=3), SpecAugment, gaussian noise. Label handling: masking for partial labels, some hand labels (species 18 TPs singled out). Post-processing: per-species scaling (linear `*= factor` or power `**= factor`) so the top-3 prediction distribution matches the estimated test distribution, refined with an estimated per-row top-X (1 to 8 labels, per the paper). Ensemble: the weak-label part alone is "a bag of around 120 models", some with horizontal-flip TTA. Compute: not stated ("close to 2,000 experiments").

### Decision log, 2nd place (Selim Seferbekov)
| Step | Kind | What | Quote from writeup (verbatim, short) | CV / LB numbers |
|---|---|---|---|---|
| 1 | Experiment | Bootstrap on TP/FP with masked BCE, then pseudo labelling | "My initial models that gave 0.86 on TP/FP alone easily reached 0.96x with pseudo labeling" | 0.86 to 0.96x (LB) |
| 2 | Decision | Repeat pseudo-label / retrain rounds until public LB stops improving | "Rounds of pseudo labeling and retraining (points 2,3) were repeated until the score on public LB didn't improve" | 4 to 10 rounds |
| 3 | Evidence | Without resampling real TP/FP, labels drift soft | "Without TP/FP sampling labels can become very soft and the score decreases after 2 or 3 rounds." | not stated |
| 4 | Observation | Encoder swaps and blends after 0.969 gave nothing; spectrogram classes depend on frequency | "we don’t need translation invariance and classes really depend on both frequency and patterns" | 0.969 public before change |
| 5 | Experiment | FreqConv: extra input channel with mel-bin index scaled 0 to 1 | "This significantly improved validation metrics" | log loss ~0.04 on TP and FP crops; "only slightly improved results on the LB" |
| 6 | Decision | No reliable CV, so no checkpoint selection; fixed 60 epochs | "Local validation did not have high correlation with the public leaderboard." | not stated |
| 7 | Evidence | Post-competition: best-CV models were poor on LB but fixable by post-processing | "they can be easily improved with  postprocessing to 97x-98x range" | val auc 0.999, log loss 0.03, LB 0.95 |
| 8 | Decision | Lesson: missed the host paper and the class-prior post-processing | "I did not know about the paper and lacked this useful information about the dataset." | final private 0.97831 (API) |

**Pipeline summary (2nd).** Backbones: Rexnet-200 and EffnetB3 (4 s crops), Rexnet-150 and EffnetB1 (8 s crops), 4 folds each. Front end: logmel at original SR, 256 mel bins, hop 512, nfft 4096, plus a FreqConv channel (mel-bin index scaled to 0 to 1). Head: "simple classification models (24 binary classes)"; pooling not stated. Loss: masked BCE on TP/FP. Augmentation, stage 1: time warping, random frequency masking below and above the TP/FP signal, gaussian noise, volume gain, spectrogram mixup (alpha 0.5, hard labels clipped to 0..1, masks added). Pseudo stages: gaussian noise, volume gain, mixup, time warping, SpecAugment, spectrogram mixup with summed soft labels. Label handling: TP/FP masks; pseudo stages sample a TP/FP crop with p=0.5 else a random crop. Pseudo labelling: soft OOF labels from a 0.5 s sliding window, ensemble of 4 folds of effnet/rexnet, retrain from scratch, 4 to 10 rounds. Training: 60 epochs of about 200 batches, CosineLR, AdamW. Inference: 0.5 s sliding window, max over the clip, average across models. No post-processing used. Compute: not stated.

### Decision log, 3rd place (SidChin)
| Step | Kind | What | Quote from writeup (verbatim, short) | CV / LB numbers |
|---|---|---|---|---|
| 1 | Observation | No working validation; many unlabelled calls inside and outside TP ranges | "there are many unlabeled samples both in and out of the range of t_min and t_max labels given in train_tp.csv" | not stated |
| 2 | Experiment | Hand-label 100 recordings | "after labeling 100 recording ids I could already get a > 0.9 public lb score" | >0.9 public |
| 3 | Decision | Relabel all of train_tp (about 1.3k recordings), some train_fp; flag rows noisy/non-noisy | "Further labeling of train_fp.csv helped the score but only minimally so I stopped at one point." | single model 0.970 public with extra labels |
| 4 | Decision | Add a licensed external frog set (Dryad) after finding the host paper, hand-labelled | "found one dataset with species in this competition with a proper license" | not stated |
| 5 | Experiment | 5 s audio for train and predict, iterative-stratified 5 folds by recording | "the LWLWRAP score was better on both public lb and local validation" | not stated |
| 6 | Decision | BCE on confident rows, Lsoft modified to apply only to negatives on noisy rows | "Lsoft loss was modified to be applied only to nonpositive samples, as I was confident in my manual labels" | not stated |
| 7 | Evidence | Pseudo labels gave little | "I didn't get much boost from pseudo labels" | not stated |
| 8 | Decision | Post-process species 3 | "We set the species 3 labels to be 1 with a 0.95 threshold and it boosted the score slightly" | final private 0.97665 (API); 308 submissions |

**Pipeline summary (3rd).** Mean blend of 8 models: Efficientnet-b7, Efficientnet-b8, HRNet w64, deitbase224, vit_large_patch16_224, ecaresnet50, 2x resnest50 (teammate meaninglesslives); "No SED just plain classifier models with GEM pooling for CNN based models". Front end: mel spectrogram at 32 kHz, hop 716, window 1366, 224 or 128 mels, "3 layers of standardized Mel Spectrograms", image (num_mel_bins, 750); 5 s chunks. Loss: BCE for confident rows, negative-only Lsoft for noisy rows (inspired by Freesound 1st place, argus-freesound); max of noisy flags under mixup. Augmentation: event-aware random 5 s sampling, pink and white noise, reverberation, time stretch, resampling from 16/48 kHz with random methods, random spectrogram window types (hann at test), 10% masking of unlabelled chunks, FMix or audio mixup with max of labels, SpecMix that drops a label when its frequency band is fully masked, bandpass noise, Freesound50k water / engine / traffic / speech / bark sounds. Label handling: manual relabel of train_tp and part of train_fp, some suspicious TPs removed, noisy vs complete flags. Pseudo labelling: some models, 0.8 threshold on 5 s windows. Inference: 5 s sliding window with overlap, max. Post-processing: species 3 set to 1 above 0.95. Training: early stopping 20 epochs, ReduceLROnPlateau factor 0.6 with warmup, Catalyst. Compute: not stated.

### Per-writeup technique blocks (ranks 1-10)

#### 1. Watercooled (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/watercooled-1st-place-solution)
- Front end: log-spectrogram / mel spectrogram computed on GPU via torchlibrosa; hard-label models take "variable time length" input, weak-label models the "full 60 seconds"; sample rate, n_fft, hop, n_mels, fmin/fmax not stated.
- Model / backbone: hard-label models EfficientNet; weak-label models efnetb0, efnetb3, seresnext26, mobilenetv2_120d; also tried object detection, Res1DNet, wav2vec. Pretrained weights not stated.
- Head / pooling: hard-label models "restricted the pooling layer to only mean pool over the frequency axis", giving 24 species channels by time; weak-label head not stated.
- Label handling: TP target 1, FP target 0, all unlabelled time masked out of the loss; some hand labels (TP labels for species 18 singled out); weak models use only TPs and FPs "that span over a 60second period" as hard negatives.
- Loss: masked BCE (hard); weak models weight pseudo labels 0.3 to 0.5 and original plus hand labels 1.
- Augmentations: mixup "with lambda=3", SpecAugment, gaussian noise, coarse dropout (on GPU); weak models also "simple augmentations and mixup".
- Training schedule: weak models trained on full data (no folds), several seeds; other details not stated.
- Pseudo-labelling: stage 2 of hard models replaces masked parts with stage-1 pseudo predictions "downweighted with factor 0.5", scaled like test predictions; weak models sample pseudo labels each time from a pool of stage-1 hard-label models (noisy student style).
- Inference: blend of hard and weak model families (scheme only in an image); weak part "a bag of around 120 models", some with horizontal-flip TTA; post-processing: per-species linear (`species_probas *= factor`) or power (`species_probas **= factor`) scaling fit so the top-3 distribution matches an LB-probed test distribution consistent with the hosts' paper, then refined with an estimated topX per row (1 to 8 labels).
- Reported effects: hand TP labels for species 18 "gave a substantial boost to LB score" (no number); object detection ">0.7 LWLRAP on full 60 second recordings" in a simple CV. No before/after LB numbers given.
- What did not work: proxy CVs (top-3 as TP LWLRAP, masked AUC) did not correlate with public LB; object detection not continued; raw-wave Res1DNet, wav2vec "none did sufficiently well"; diminishing returns from hand labelling species missed by the TP/FP detector.
- Compute: not stated ("close to 2,000 experiments").

#### 2. Selim Seferbekov (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/selim-seferbekov-2nd-place-solution)
- Front end: logmel, "256 mel bins", "512 hop length", "original SR", "4096 nfft"; extra FreqConv channel holding the mel-bin number scaled to 0..1; crops 4 s (Rexnet-200, EffnetB3) or 8 s (Rexnet-150, EffnetB1).
- Model / backbone: Rexnet-200, Rexnet-150, EffnetB3, EffnetB1; pretrained weights not stated.
- Head / pooling: "simple classification models (24 binary classes)"; pooling not stated.
- Label handling: stage 1 uses all TP/FP with crops around signal centre and masked BCE; pseudo stages sample a TP/FP crop "with p=0.5" otherwise a random crop, which "partially solves confirmation bias problem".
- Loss: masked BCE.
- Augmentations: stage 1: time warping, random frequency masking below and above the TP/FP signal, gaussian noise, volume gain, spectrogram mixup with "constant alpha (0.5) and hard labels with clipping (0,1)", masks added. Pseudo stages: gaussian noise, volume gain, mixup, time warping, spec augment, spectrogram mixup with soft labels summed from two samples.
- Training schedule: "60 epochs (around 200 batches in each epoch) with CosineLR and AdamW optimizer", no best-checkpoint selection; 4 folds.
- Pseudo-labelling: soft pseudo labels from a 0.5 s sliding window, OOF ensemble of 4 folds of effnet/rexnet, retrain from scratch, "around 4-10 rounds to converge".
- Inference: "0.5 second sliding window and took max probabilities for the full clip and then averaged predictions from different models"; 4 models x 4 folds; no post-processing.
- Reported effects: pseudo labelling: "0.86 on TP/FP alone" -> "0.96x"; first pseudo experiment 0.969 public; FreqConv: crop log loss "around 0.04", "only slightly improved results on the LB"; best-CV models "auc 0.999, log loss 0.03" scored 0.95, post-competition post-processing lifts them "to 97x-98x range".
- What did not work: swapping encoders and blending after 0.969; pseudo rounds without TP/FP sampling ("the score decreases after 2 or 3 rounds"); EfficientNet alone overfits more than Rexnet.
- Compute: not stated.

#### 3. SidChin (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/sidchin-3rd-place-solution)
- Front end: "32kHz sampling rate, a hop size of 716, a window size of 1366, and 224 or 128 Number of Mels"; "3 layers of standardized Mel Spectrograms"; image "(num_mel_bins, 750)"; 5 s audio.
- Model / backbone: Efficientnet-b7, Efficientnet-b8, HRNet w64, deitbase224, vit_large_patch16_224, ecaresnet50, 2x resnest50; pretrained weights used (training without them failed).
- Head / pooling: "No SED just plain classifier models with GEM pooling for CNN based models".
- Label handling: entire train_tp hand relabelled, part of train_fp, suspicious TPs removed, recordings flagged noisy / non-noisy by label completeness; hand-labelled external Dryad frog dataset.
- Loss: BCE on non-noisy samples; Lsoft "modified to be applied only to nonpositive samples" on noisy samples; under mixup, max of noisy flags.
- Augmentations: event-aware random 5 s crop (t_min_ref = t_min minus period/2, t_max_ref = t_max minus period/4); pink noise; white noise; reverberation; time stretch; resample 16 kHz or 48 kHz data to 32 kHz with `['kaiser_best', 'kaiser_fast', 'fft', 'polyphase']`; random spectrogram window `['flattop', 'hamming', ('kaiser', 4.0), 'blackman', 'hann']` (hann at test); "masking out non labeled chunks of the audio with a 10% chance"; FMix or audio mixup with max of labels; SpecMix with one strip per axis, dropping a label when its f_min to f_max range is fully masked; bandpass noise; Freesound50k water, engine/motor, honk/traffic/horn, speech, bark.
- Training schedule: 5 folds by iterative stratification over recording ids (two different fold partitions mixed); early stopping 20 epochs counted from min LR 9e-6; ReduceLROnPlateau factor 0.6 with warmup epochs, best weights reloaded on LR drop; Catalyst; optimizer and batch size not stated.
- Pseudo-labelling: some models; "0.8 threshold for labels generated with 5-second windows"; raw predictions as targets did not help.
- Inference: 5 s sliding window with overlap, max; mean blend of 8 models; species 3 set to 1 when above 0.95.
- Reported effects: 100 hand-labelled recordings -> "> 0.9 public lb"; single model with extra labels "0.970 on public lb"; 5 s duration better "on both public lb and local validation" (no numbers); species 3 threshold "boosted the score slightly".
- What did not work: no pretrained weights, timeshift, Cornell confusable species as distractor noise, plane and rain sounds, PCEN / deltas / CQT, Random Power, TTA with window types, manifold mixup with resnest50, Switchnorm, Examplar norm, Context Gating, three-chunk 3-layer image, lsep and Asymmetric loss, fixed validation mask, SIREN layer.
- Compute: not stated (308 submissions).

#### 4. Hot Pursuit (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/hot-pursuit-4th-place-solution-5th-public-lb)
- Front end: not stated (spectrogram); stage-2 SED crops "Random 5 seconds crops around pseudolabeled regions".
- Model / backbone: stage 1 SED EfficientNet-B1, B3; stage 2 SED EfficientNet-B0, B1, MobileNetV2, DenseNet121 and plain EfficientNet-B1, ResNet34, SE-ResNeXt50; stage 3 single-class semantic segmentation for classes 3, 11, 18. "imagenet performs best".
- Head / pooling: SED (framewise output used for pseudo labels); plain classifiers otherwise not stated.
- Label handling: stage 1 "only TP labels on 26 classes (for each song_type)"; stage 2 trains on pseudo labels only, TP pseudo plus "random 2000 samples from FP pseudolabels for each fold", soft labels 0.9.
- Loss: BCE (stage 1, usual classification); "modified LSEP loss" (stage-2 SED).
- Augmentations: SpecAugment, Noise, CutMix pasting TP regions into random time regions of other TP and FP audio; stage-2 SED: GaussianNoiseSNR, PinkNoiseSNR, PitchShift, TimeShift, VolumeControl.
- Training schedule: 5 folds; rest not stated.
- Pseudo-labelling: SED framewise pseudo labels for TP (OOF), FP and test; usual classifiers pre-trained on test pseudo labels.
- Inference: class balancing multipliers for 3rd and 18th class; SED TTA over crop sizes "2, 5, 10, 20, 30 and 60 seconds"; segmentation polish `class_score * (1 + 0.1 * num_instances) if num_instances > 0 else  class_score * 0.9`.
- Reported effects: stage 1 balancing: public "0.909 -> 940", private "0.915 -> 0.938"; best SED single model (5 fold) public 0.957, private 0.963; best usual classifier public 0.952, private 0.959; stage-2 ensemble public 0.965 (private 0.969); with segmentation polish public 0.969 (private 0.971).
- What did not work: PANN / audio-pretrained weights, "fat" encoders, focal loss with soft penalty, multiclass segmentation, raw-audio 1D convolutions; segmentation for other classes gave no public LB gain.
- Compute: not stated.

#### 5. birdcall revenge (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/birdcall-revenge-5th-place-solution-training-strat)
- Front end: Theo Viel's npz dataset "(32 kHz, 128 mels)", 128x3751 image per 60 s; 512-pixel windows; train windows overlap 49 pixels (8 windows), test windows overlap 256 (14 windows).
- Model / backbone: Resnet18 with SED header (teammates use other base models); ImageNet transfer via stage 1.
- Head / pooling: SED; trains on clipwise output (`clipwise_preds_att_ti`), predicts with framewise output.
- Label handling: stage 1 tp_train plus "30 sampled fp_train"; stage 2 loss only on labelled frames, positives from train_tp only (1), negatives from train_fp only (-1).
- Loss: BCEWithLogits summed over positive and negative labelled entries; relabel soft positive loss weighted 0.5.
- Augmentations: "last layer mixup".
- Training schedule: stage 1 Adam lr 1e-3, CosineAnnealingLR(max_T=10), 50 epochs; stages 2 and 3 Adam lr 3e-4, CosineAnnealingLR(max_T=5), 5 epochs; MultilabelStratifiedKFold, validation from tp_train only.
- Pseudo-labelling: stage 3 trains on team-ensemble relabels: average ">0.5" soft positive, "<0.01" soft negative; "Don't use soft negative".
- Inference: sliding windows, max pooling per patch; team ensemble of each member's best model.
- Reported effects: CV/Public/Private by stage: 1st 0.7889/0.842/0.865, 2nd 0.7766/0.874/0.878, 3rd 0.7887/0.949/0.951; "3rd stage's re-labeled LWRAP is 0.9621".
- What did not work: TTA, 26 classes, label weight loss, label smoothing (but helped teammate kuto); stage 1 called "not important" (Ahmet skips it).
- Compute: Google Colab.

#### 6. Tropic Thunder (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/tropic-thunder-6-solution-tropic-thunder-no-hand-l)
- Front end: linear spectrogram ("not MEL"); per-class fixed time and frequency crop of each TP/FP, e.g. class 0 "5906.25 Hz" to "8250 Hz", "1.29s"; resized to a fixed image size. Sample rate, n_fft, hop not stated.
- Model / backbone: timm model, `pretrained=True`, `in_chans=1+a.coord`; architecture name not stated; second post: backbones varied across the timm ImageNet results list; plus SED models (public SED starter base).
- Head / pooling: plain image classifier with 26 logits; Dropout2d on input; CoordConv-style frequency channel.
- Label handling: 26 classes (species with two songs split); unlabelled classes NaN and masked; Xeno Canto recordings as weak negatives labelled 0.1; "No hand labels".
- Loss: "masked Focal loss" (accidental; author says BCE should work better).
- Augmentations: time jitter (10% of time length), white noise (3 dB); Mixover (beta,alpha=4; lambda clipped 0.2 to 0.8; NaN-aware label union; class-balanced resampling); SED: mixup, intelligent cropping.
- Training schedule: 5 folds; rest not stated.
- Pseudo-labelling: OOF pseudo labels on non-labelled train parts to mine TPs, "manually balanced".
- Inference: rank ensemble, 97% Tropic Model, 3% SED ensemble; two final ensembling schemes shown only as images in 220981.
- Reported effects: single 5-fold Tropic model "0.961 private, 0.956 public"; SED model "0.91760 in Public (0.92270 in Private)" (220981).
- What did not work: not stated.
- Compute: 220981: antorsae "6x3090", amezet "3x3090 + 2x2080Ti", jpison "1x3090", pavelgonchar "2x3090"; Tropic Model built in about 7 days; PyTorch, Fastai.

#### 6. Tropic Thunder, second post by amezet (https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220981)
- Front end, head, loss, label handling, training schedule, pseudo-labelling, what did not work: not stated beyond the main post.
- Model / backbone: SED model from https://www.kaggle.com/gopidurgaprasad/rfcx-sed-model-stater; Tropic Model with many timm backbones ("the more diversity we have, the better score we got").
- Augmentations: SED model "improving with mixup, intelligent cropping, better schedule".
- Inference: two ensembling schemes for the two selected submissions (images only).
- Reported effects: SED model 0.91760 public, 0.92270 private.
- Compute: 6x3090 + 3x3090 + 2x2080Ti + 1x3090 + 2x3090 across members; team timeline January 19th, February 1st, February 10th.

#### 7. Beluga & Peter (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/beluga-peter-7th-place-solution-beluga-peter)
- Front end: resample to 32kHz, "3 seconds duration chunks" with "a 1-second step"; mel bins 128, 192, 256, 288; 3-channel trick "n_mel=(128, 192, 256), n_fft=(1024, 1594, 2048)" resized to the same height; torchlibrosa.
- Model / backbone: PANN cnn14 (Beluga's Cornell model, one input channel), EfficientNet B0, B1, B2, Densenet 121, Resnet-50, Resnest-50, Mobilnet v3 large 100; pretrained weights not stated.
- Head / pooling: SED attention head (mean over frequency, max_pool1d + avg_pool1d kernel 3, dropout 0.5, fc1, att_block, clipwise and framewise outputs).
- Label handling: large manual labelling with Beluga's annotation app.
- Loss: "BCE loss (PANN version)".
- Augmentations: roll (`np.roll` random shift); audio mixup with `w = np.random.uniform(0.3, 0.7)`, labels clipped union; `SpecAugmentation(time_drop_width=16, time_stripes_num=2, freq_drop_width=16, freq_stripes_num=2)`.
- Training schedule: 4 folds; "10 epochs (15 with a higher probability of mixup)"; "Adam (1e-3; *0.9 after 5 epochs)"; best validation LWRAP epoch kept.
- Pseudo-labelling: added after a 0.950 public ensemble, then everything retrained.
- Inference: "80+ models (all of them trained with 4-folds)"; window/post-processing not stated.
- Reported effects: first batch of hand labels -> "0.93x" with PANN cnn14 ensemble; pseudo labels: 0.950 -> "0.96x".
- What did not work: not stated.
- Compute: not stated.

#### 8. SHINO (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/shino-8th-place-solution)
- Front end: "sr=48000,5s", "window_size=2048,hop_size=512,mel_bins=256".
- Model / backbone: PANNsDense161 (best); also EfficientNet_b0, Dense121.
- Head / pooling: SED, framewise output max.
- Label handling: multi-class multi-label hand labels on 5 s chunks around TPs, 2428 clips; class counts s3 1257, s12 520, s18 512 ... s6 97.
- Loss: BCEFocalLoss(α=0.25,β=2) for the example model; ensemble uses FocalLoss, FbetaLoss+FocalLoss, ResampleLoss.
- Augmentations: GaussianNoise(p=0.5), GaussianSNR(p=0.5), FrequencyMask(min_frequency_band=0.0, max_frequency_band=0.2, p=0.3), TimeMask(min_band_part=0.0, max_band_part=0.2, p=0.8), PitchShift(min_semitones=-0.5, max_semitones=0.5, p=0.1), Shift(p=0.1), Gain(p=0.2).
- Training schedule: MultilabelStratifiedKFold 5 fold; "GradualWarmupScheduler,CosineAnnealingLR(lr = 0.001,multiplier=10,epo35)".
- Pseudo-labelling: a struck-through sentence says it did not work and was not used; otherwise not stated.
- Inference: stride=1, framewise max; TTA only in final ensemble; 15-model ensemble.
- Reported effects: single PANNsDense161 public 0.95548, private 0.96300.
- What did not work: over/undersampling to balance classes ("the LB became worse").
- Compute: not stated (hand labelling "about a week").

#### 9. Chris Deotte (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/chris-deotte-9th-place-post-process-lb-0-926-to-lb)
- Front end: librosa `feature.melspectrogram` + `power_to_db`, sampling rate 32_000, n_mels 384, n_fft 2048, hop_length 512, win_length 2048; arrays (384, 3751); normalized `(img+87)/128`; random 384x384 crops, 20Hz to 16_000Hz, 6.14 seconds, each containing at least 75% of a TP or FP.
- Model / backbone: EfficientNetB2 (TF); weights not stated.
- Head / pooling: GlobalAveragePooling2D, Dense(24, sigmoid).
- Label handling: TP and FP CSVs concatenated; 48-vector of 24 labels + 24 masks.
- Loss: masked binary cross-entropy times 24.
- Augmentations: albu.CoarseDropout, albu.RandomBrightnessContrast.
- Training schedule: Adam lr 1e-3, reduce on plateau factor=0.3, patience=3; monitored val_loss.
- Pseudo-labelling: not stated.
- Inference: ensemble of image sizes and backbones; post-processing: per-species odds scaling `new odds = factor * old odds`, factors from (his choice) mean test prediction odds divided by training odds, or LB probing with one column of ones, or Table 2 of the hosts' paper.
- Reported effects: single model private 0.921 -> 0.958 with PP; ensemble 0.926 -> 0.963 with PP ("+0.037").
- What did not work: not stated.
- Compute: not stated.

#### 10. RNA (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/rna-10th-place-solution-agnostic-loss-for-semi-sup)
- Front end: 5 s window centred on the TP/FP; 3-channel librosa mel (power 1, power 2, delta); variant: power-1, delta, delta-delta. Sample rate, n_fft, hop not stated.
- Model / backbone: ResNeSt-50, ResNeSt-101, EfficientNet-b1, ResNeSt as SED encoder; weights not stated.
- Head / pooling: not stated (SED variant uses SED head).
- Label handling: "Agnostic loss": TP 1, FP 0, unlabelled 0.5 and excluded.
- Loss: BCEWithLogitsLoss with unlabelled entries neutralised.
- Augmentations: GaussianNoiseSNR, PinkNoiseSNR, TimeShift, VolumeControl; swap first and last half of the audio; random constant before normalisation; jiggle window up to 1 second around `t_mid`; avoided SpecAugment.
- Training schedule: not stated.
- Pseudo-labelling: iterative: ensemble frames with very high/low probability conservatively thresholded into new TP/FP, repeated until each recording had at least 2 frames labelled.
- Inference: overlapping windows, step 2.5 seconds, max per class (top-3 mean tried, no notable change); weighted average roughly by model performance.
- Reported effects: zeroing species 19 "usually improved the LB score by 0.001" (not in best sub); agnostic loss "substantially better LB scores" (no numbers).
- What did not work: separate models per frequency range, EfficientNet alone, larger models (ResNeSt101, EfficientNet b3), TP-only training, whole-clip models.
- Compute: not stated.

### Per-writeup technique blocks (rank > 10)

#### 11. CPMP (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/cpmp-11th-place-the-0-931-magic-explained-image-cl)
- Front end: log mel crops bounded by t_min/t_max and f_min/f_max, not resized; padded to 4 seconds, longer crops resized on time axis; linear gradient on frequency axis as positional encoding.
- Model / backbone: EfficientNet B0 then B3; his Cornell birdsong model.
- Head / pooling: not stated.
- Label handling: 26 classes (species x song type); one known label per crop, other classes masked; no nocall, no secondary labels.
- Loss: masked BCE.
- Augmentations: noise "as in the first solution in that competition".
- Training schedule: not stated; validation proxy roc-auc on the crop classification task.
- Pseudo-labelling: noisy student, mean teacher and others implemented; improved weaker models, not the best ones.
- Inference: sliding crops per test recording, overall max, each of the 26 classes separately.
- Reported effects: first sub 0.931; B3 0.945; last-day external-data models best 0.950 private (5 folds) but not better on public; Chris's PP on best selected sub "0.7390 on private LB" (as written, likely typo, UNVERIFIED).
- What did not work: semi-supervised methods on best models; external data on public LB.
- Compute: not stated.

#### 13. Ryan Epp (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/ryan-epp-13th-place-solution-mean-co-teachers-and-)
- Model / head: SED + resnet34 (mean teacher), densenet 121 (co-teaching, heavy mixup).
- Label handling / pseudo: mean teacher on centred positives + random unlabelled samples (consistency + BCE), 5-fold OOF pseudo labels; co-teaching where only pseudo labels can be ignored, never train_tp / train_fp labels; second-round pseudo labels for heavy-mixup stage.
- Augmentations: `AddGaussianNoise(p=0.5, max_amplitude=0.033)`, `AddGaussianSNR(p=0.5)`, `FrequencyMask(min_frequency_band=0.01, max_frequency_band=0.5, p=0.5)`, `TimeMask(min_band_part=0.01, max_band_part=0.5, p=0.5)`, `Gain(p=0.5)`; mixup 60% of the time, `Beta(5,5)`, labels OR-ed, on log mel only.
- Schedule: 80 epochs final stage, about 32 earlier; 5 folds.
- Inference: average of mean and max of clip-wise and frame-wise predictions; ~90 models geometric mean.
- Reported effects: mean teacher 0.865 -> co-teaching 0.906 -> heavy mixup 0.940 -> ensemble 0.943 (public).
- What did not work: audio-domain mixup; plain Noisy Student "doesn't work very well".
- Not stated: front-end parameters, loss beyond BCE/consistency, compute.

#### 14. Is species id your target? (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/is-species-id-your-target-14th-place-solution-bina)
- Front end: per species_id x songtype crops between min and max observed frequency, duration "2 times the max duration"; resized to 128 x 256, scaled 0 to 1.
- Model: single B0 binary classifier (species identity recovered from the crop's frequency range).
- Augmentations: random noise; add a false positive sample of the same species_id to the audio, label unchanged.
- Pseudo: generate pseudo-labels, retrain.
- Inference: mean of max 3 probabilities per species_id per recording.
- Reported effects: first single model 0.921 public (0.927 private); pseudo labelling + blending -> 0.948 private.
- Not stated: sample rate, loss, schedule, what did not work, compute.

#### 16. かえる&Hiraiwa&修論 (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/hiraiwa-17th-place-solution) (title says 17th)
- Image models: log-mel patches cropped on the fly from TP/FP boxes, resized ((244, 244) to (456, 456)); tf_efficientnet_b0 to b5 `_ns` weights via timm; GaussianNoise, Gain, PitchShift (audiomentations), HorizontalFlip; AdamW with linear warmup; BCEFocalLoss; F1 at threshold 0.5 monitored; stacking model over 8 of them -> public 0.942.
- SED models: PANNs head, EfficientNet or ResNeSt encoder; rank average of 11 -> public 0.901, private 0.911. kaerururu x2 (EffnB0 starter, 3ch, 10sec clip, waveform mixup, TP+FP then pseudo-labelled TP, tta=10; 0.882, 0.873); arai x5 (ResNeSt50 or EfficientNetB3, AddPinkNoiseSNR / VolumeControl / PitchShift, TP only; 0.879 to 0.870); Y.Nakama x4 (ResNeSt50 or ResNet200D, mixup, 2-stage framewise+clip loss then clip loss, TP only; 0.863 to 0.871).
- Final: ranking average of image and SED models.
- What did not work: SED models "couldn't break 0.90"; LB varied "quite randomly w.r.t CV score".
- Not stated: sample rate and mel parameters, compute.

#### 18. (blank team name, hengck23 per compilation) (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/completed-rank-19th-solution-in-13-days-lb-0-937-0) (title says 19th)
- Front end: log mel with "modified PCEN denoising", n_fft 2048, win_length 2048, hop_length 512, 128 mels; 10 s clip = 128x938.
- Model: sliding-window conv classifier on resnet34 with first max pooling removed (stride 16); also efficientB0, resnet50; heavy dropout.
- Label handling / loss: TP + FP annotations, BCE; no pseudo labels; monitors separate TP and FP validation log loss and top-1 LRAP.
- Augmentations: TP random shift 0.02 sec; FP random shift, random flip, mixup, cut and paste; more FP augmentation lowered FP val loss and improved public LB.
- Reported effects: 5-fold resnet34 0.937/0.939 (public/private); single fold 0.881/0.888; final ensemble 0.945/0.943; top-1 pseudo labels "about 95% accurate for LB score of 0.94" (not used).
- Compute: HP Z8 workstation, "quadro rtx 8000, NVlink 96GB", 13 days; smaller batch with gradient accumulation gave inferior results.

#### 21. Vasiliy Kotov (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/vasiliy-kotov-21st-place-solution-fp-co-teaching-w)
- Front end: mels 380, FTT 4096, window 1536, hop 400, fmin 50, fmax 15000; train random crop 10 s centred then 6 s; predict 6 s crops stride 2 s, max; 720 x 380 image.
- Model: EfficientNetB2, B4, B7 (noisy student weights), FC after adaptive average pool.
- Loss / labels: TP training BCE on confident (target 1) + LSoft beta 0.7 on noisy (target 0); FP training balanced TP/FP batches, loss only on TP/FP-listed outputs; FP co-teaching: 50% lowest loss (confident x2), 45% ignored, 5% highest loss with flipped target.
- Augmentations: Gaussian noise; random crop + resize (40 and 20 pixels); frequency band filtering with sigmoid edges; frequency band mixup (3 samples).
- Schedule: 5 stratified KFold or 7-fold stratified shuffle split (test 0.3); best epoch by BCE on confident samples.
- Reported effects: LSoft B7 0.912-0.915 vs BCE 0.895-0.900; FP B2-B4 0.887-0.893; TP+FP ensemble 0.929; co-teaching B2 0.925 (first try 0.830 TP / 0.880 FP); final 0.941 public, 0.944 private.
- What did not work: SpecAugment, sum mixup, hyper column heads, CBAM, dense convolutions; FOCI / SELFIE impractical.
- Not stated: sample rate, compute.

#### 23. Some Team Name (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/some-team-name-23rd-place-solution-supervised-cont)
- Model / loss: densenet121 audio tagging, BCE; positive and negative learning (species with FP and no TP in a recording forced to 0).
- Training: class-balanced sampling 8 classes per batch, batch 64 (32 for bigger models); cyclical LR 0.0001 to 0.001, step 3 epochs; 100 epochs with early stopping; LookAhead + Adam (sync_period 10, slow_step_size 0.5); Supervised Contrastive pretraining.
- Augmentations: non-overlap time cutmix; MixStyle.
- Inference: multi-scale inference, per-class window size chosen by CV (class 3 call ~0.7 s, class 23 ~8 s).
- Reported effects: baseline "slightly above 0.8"; SCL 0.81x -> 0.85x; cutmix 0.85x -> 0.88x; MixStyle 0.88x -> 0.89x; MSI 0.89x -> 0.91x; PL/NL 0.91x -> 0.92x; best single ~0.92 public / 0.93 private; final 0.942 public, 0.943 private.
- What did not work: autoencoders, GANs, SimCLR, Cola pretraining; masked loss, post-processing, pseudo-labelling "could not really make them work effectively".
- Not stated: front-end parameters, compute.

#### 25. Random_prediction (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/random-prediction-s3-class-postprocessing-0-008-on)
- Post-processing: s3 predictions scaled 1.5x (positive probabilities, not logits); rationale: s3 most ubiquitous, gets 0 targets next to other labels without loss masking.
- Reported effect: private 0.933 -> 0.941 (+0.008), also helped public.
- Did not work: same trick on other classes.
- Not stated: front end, model, loss, augmentations, schedule, pseudo labels, compute.

#### 27. Miguel Pinto (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/miguel-pinto-27th-place-simple-solution-0-932-publ)
- Front end: 32000 Hz npy waveforms; n mels 128, hop length 640; 128x1024 crops around TPs; spectrograms on GPU with nnAudio.
- Model: densenet121 (best), ResNeSt50 second; fastai head `create_head(num_features*2, num_classes, ps=0.8)` with AdaptiveConcatPool2d.
- Loss: cross entropy (single-label).
- Augmentations: ClippingDistortion(max_percentile_threshold=10, p=0.25), PitchShift(min_semitones=-8, max_semitones=8, p=0.25), mixup.
- Training: fit_one_cycle 30 epochs, lr 1e-3, wd 3e-2, bs 32, fp16, gradient clip 0.5; 5 folds.
- Inference: tiles of width 64, 128, 256, max per class, averaged.
- Reported effects: 128-width inference 0.925 -> average of 3 widths 0.928 (public); final 0.932 public, 0.940 private.
- Compute: GTX 1080, about 1 minute per epoch.
- Not stated: pseudo labels, what did not work.

#### 32. YoonSoo (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/yoonsoo-32nd-place-solution-what-worked-for-me)
- Front end: 24 frequency crops per clip by species fmin/fmax; no resize, infer on full image.
- Model / head: efficientnet-b0; global average pooling over positive values only.
- Loss / labels: TP and FP crops, LSoft for unknown labels; 3 stages BCE pseudo training, then 2 stages LSEP (soft-label version).
- Augmentations: Gaussian/Pink NoiseSNR, PitchShift, TimeStretch, TimeShift, VolumeControl, Mixup (union of labels), SpecAugment.
- Validation: clip-wise LWLRAP on known labels only, "correlated with LB quite well on my fold0".
- Reported effects: baseline "~0.8"; 0.927 public with efficientnet-b0 fold0 3 seed average.
- What did not work: 5-fold ensembling (average, rank mean, scaling, pairwise differences) worsened score.
- Not stated: sample rate, schedule, compute.

#### 33. Exodia (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/exodia-33rd-place-solution-sed-model)
- Front end: random 60/9 s crops of mel spectrogram (60/2 to 60/20 tried; 60/9 and 60/10 best).
- Model: SED (shinmura0 discussion 211007), EfficientNet-B3; team ensemble of 3 SED + 4 non-SED models.
- Loss / schedule: BCELoss, SGD, CosineAnnealingLR, LR 0.15 (lower LR hurt); 4-fold multilabel-stratifiedkfold.
- Augmentations: denoise at p=0.1 (others did not work).
- Inference: 17 half-overlapping 60/9 s windows, max.
- Reported effects: best single model public 0.919, private 0.927.
- What did not work: pseudo labels (train/test, soft/hard), class-3-specific model, most augmentations.
- Not stated: sample rate and mel parameters, compute.

#### 38. Victor Zaguskin (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/victor-zaguskin-38-place-writeup-image-classificat)
- Front end: 5-second cut (better than 10 s).
- Model: EfficientNet B2 then B4, TensorFlow on Kaggle TPU / Colab.
- Loss / labels: FP data with masked BCE / BCEFocal; TP with label smoothing 0.2 or BCEFocal.
- Augmentations: mixup, cutmix.
- Inference: average of well-scoring submissions (rank average about 0.001 better); s3 x2.5 and s7 x2.
- Reported effects: best code version ".89+" private; ensemble .912; s3 trick -> .93 private (.918 public); with Chris's post-processing 0.95467 private.
- Compute: Kaggle TPU, under 3 hours.
- Not stated: schedule, pseudo labels, what did not work.

#### 43. 光速の寄せ (https://www.kaggle.com/competitions/rfcx-species-audio-detection/writeups/43rd-place-solution)
- Front end: sample_rate 48000, window_size 1024, hop_size 560, mel_bins 850, fmin 50, fmax 14000 (858-850 resolution); random TP clip 10 sec.
- Model: SED with weak label training; EfficientNet B0/B3 (ResNest50 in resolution sweep).
- Loss / labels: BCE, only TP labels; 2nd stage teacher-student with gradually increased model prediction ratio for missing labels; probabilistic MixUp (PSLA).
- Augmentations: MixUp(alpha=0.1); no noise injection.
- Schedule: Epoch 30, Adam(lr=0.001) + CosineAnnealing(T=10), batch size 6; 5 folds.
- Inference: framewise output with moving average `cv2.blur(data[i],(1,31))`; simple average of stage 1 and stage 2.
- Reported effects: resolution sweep (ResNest50) 1501-64 0.692, 3001-128 0.805, 6001-64 0.725, 1501-256 0.761, 751-512 0.823, 1501-512 0.821; moving average EfficientNetB3 0.785 -> 0.840; B0 5 folds 0.916; ensemble 0.924 public; B0 751-512/751-751/858-850 0.893/0.904/0.916, B3 0.913/0.912/0.900.
- What did not work: earlier "discovering missing labels and re-train"; noise injection.
- Not stated: compute.

Forum posts 220458 (personal bronze-medal note) and 220339 (link compilation) have no technical content, so no technique block.

#### extra. kingeee22, "My First Competition Medal (Top 7%)" (https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220458)
- No technical content: a thank-you post. Only facts stated: the team finished "exactly 3 places higher than public LB" with a bronze medal, and a final submission was not made because "the GPU quota was not enough".
- Not stated: front end, backbone, head, labels/loss, augmentations, training, pseudo-labels, inference, CV/LB effect, what did not work.

#### extra. kmldas, "Top Solutions and Approaches: Rainforest Audio Detection" (https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220339)
- No technical content: a link compilation of top-50 solution posts and code ("consolidating the top 50 results, as they become available"). Useful as an index: it lists a second rank-3 code link (meaninglesslives, https://www.kaggle.com/meaninglesslives/rfcx-minimal) and the 9th-place post-process notebook (https://www.kaggle.com/cdeotte/rainforest-post-process-lb-0-970).
- Not stated: any technique detail of its own.

Blocks / writeups found: 26 / 26.

### Repos, papers and external links
- 1st: torchlibrosa STFT (https://github.com/qiuqiangkong/torchlibrosa/blob/master/torchlibrosa/stft.py); Chris Deotte thread https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/220389; hosts' research paper (not linked by 1st).
- 2nd: ReXNet paper https://arxiv.org/abs/2007.00992.
- 3rd: hand-label permission thread https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/197735; Dryad frog data https://datadryad.org/stash/dataset/doi:10.5061/dryad.c0g2t and re-upload https://www.kaggle.com/dicksonchin93/eleutherodactylus-frogs; extra labels https://www.kaggle.com/dicksonchin93/extra-labels-for-rcfx-competition-data; iterative-stratification https://github.com/trent-b/iterative-stratification; FMix https://arxiv.org/abs/2002.12047; SpecMix DCASE2019 report http://dcase.community/documents/challenge2019/technical_reports/DCASE2019_Bouteillon_27_t2.pdf; Freesound50k https://zenodo.org/record/4060432; argus-freesound https://github.com/lRomul/argus-freesound; Random Power https://www.kaggle.com/c/birdsong-recognition/discussion/183269; Asymmetric loss https://arxiv.org/abs/2009.14119; SIREN https://vsitzmann.github.io/siren/; teammate notebook https://www.kaggle.com/meaninglesslives/rfcx-minimal.
- 5th: code https://github.com/trtd56/RFCX; Theo Viel npz dataset thread https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/198048; shinmura0 SED thread https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/209684; last-layer mixup blog https://medium.com/analytics-vidhya/better-result-with-mixup-at-final-layer-e9ba3a4a0c41; iterative-stratification.
- 6th: CoordConv https://arxiv.org/abs/1807.03247; mixup https://arxiv.org/abs/1710.09412; Xeno Canto data https://www.kaggle.com/rohanrao/xeno-canto-bird-recordings-extended-a-m.
- 7th: annotation app thread https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/220305; Cornell solution https://www.kaggle.com/c/birdsong-recognition/discussion/183407.
- 8th: data https://www.kaggle.com/shinoda18/rainforest-data.
- 9th: hosts' paper https://www.sciencedirect.com/science/article/pii/S1574954120300637 (Table 2, Section 2.4); notebook https://www.kaggle.com/cdeotte/rainforest-post-process-lb-0-970.
- 10th: ResNeSt https://github.com/zhanghang1989/ResNeSt and https://arxiv.org/abs/2004.08955; SpecAugment https://arxiv.org/abs/1904.08779; augmentation notebook https://www.kaggle.com/hidehisaarai1213/rfcx-audio-data-augmentation-japanese-english.
- 11th: hosts' related paper https://www.sciencedirect.com/science/article/abs/pii/S0003682X20304795; host paper https://reader.elsevier.com/reader/sd/pii/S1574954120300637; Cornell model https://www.kaggle.com/c/birdsong-recognition/discussion/183219.
- 13th: Noisy Student https://arxiv.org/abs/1911.04252; Co-Teaching https://arxiv.org/abs/1804.06872; notebook https://www.kaggle.com/reppic/mean-teachers-find-more-birds.
- 14th: CPMP hint thread https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/212610; images in https://github.com/PRATEEKKUMARAGNIHOTRI/CMS-trigger.
- 16th: PANNs https://github.com/qiuqiangkong/audioset_tagging_cnn; birdcall 6th https://github.com/koukyo1994/kaggle-birdcall-6th-place; SED starter https://www.kaggle.com/gopidurgaprasad/rfcx-sed-model-stater; audiomentations https://github.com/iver56/audiomentations; timm.
- 18th: https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/220379.
- 21st: code https://github.com/MPGek/mpgek-rfcx-species-audio-detection-public; co-teaching https://arxiv.org/pdf/1804.06872.pdf, https://github.com/bhanML/Co-teaching; https://arxiv.org/pdf/1901.01189.pdf.
- 23rd: code https://github.com/dathudeptrai/rfcx-kaggle; SupCon https://arxiv.org/abs/2004.11362; MixStyle https://openreview.net/pdf?id=6xHJ37MVxxp.
- 27th: https://github.com/mnpinto/dl_pipeline; nnAudio https://github.com/KinWaiCheuk/nnAudio.
- 32nd: LSoft https://github.com/lRomul/argus-freesound/blob/master/src/losses.py; LSEP https://www.kaggle.com/c/freesound-audio-tagging-2019/discussion/97926.
- 33rd: SED thread https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/211007; denoise thread https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/214019.
- 38th: https://www.kaggle.com/vzaguskin/training-rfcx-tensorflow-tpu-effnet-b2-with-fp; starters https://www.kaggle.com/ashusma/training-rfcx-tensorflow-tpu-effnet-b2, https://www.kaggle.com/aikhmelnytskyy/resnet-tpu-on-colab-and-kaggle.
- 43rd: DCASE2020 report http://dcase.community/documents/challenge2020/technical_reports/DCASE2020_Chan_6.pdf; https://arxiv.org/abs/2102.01243; https://www.kaggle.com/c/rfcx-species-audio-detection/discussion/208830.
- 6th (second post 220981): repo images https://github.com/amezet/kaggle_rfcx; timm results list https://github.com/rwightman/pytorch-image-models/blob/master/results/results-imagenet.csv; SED starter https://www.kaggle.com/gopidurgaprasad/rfcx-sed-model-stater.
- Compilation (220339): links to all writeups above plus 3rd place code https://www.kaggle.com/meaninglesslives/rfcx-minimal and 9th place code https://www.kaggle.com/cdeotte/rainforest-post-process-lb-0-970.
- 220458: no external links.


## BirdCLEF 2021: Birdcall Identification (`birdclef-2021`)

### Facts
- Open date: 2021-04-01 (API, Timeline page). Final deadline: 2021-06-01 23:59 UTC; the deadline "has been extended 24 hours from May 31, 2021" (Timeline page). Entry and team-merger deadline: May 24, 2021 (Timeline page).
- Teams: 816 (API totalTeams). Host recap: "1,004 participants on 816 teams" and "9,307 submissions from 70 countries" (host recap thread 243557; same numbers in the CLEF overview paper).
- Prize: USD 5,000 total (API): 1st $2,500, 2nd $1,500, 3rd $1,000. Separate optional "Best working note award": GCP cloud credit of $5,000 for the best BirdCLEF working note (Prizes page).
- Metric: API name "F-Score Beta (Micro)". Evaluated on "row-wise micro averaged F1 score". For each `row_id` (one 5-second time window of a soundscape) submit "a **space delimited** list of the set of unique `birds` that made a call beginning or ending in that time window"; if no bird calls, use the code `nocall` (Evaluation page). The CLEF overview paper adds that micro precision/recall are computed per segment (row) and "The average across all (segment-wise) micro-F1 scores was used as the final metric", with `nocall` acting "as an additional class label for non-events" (overview paper).
- Public/private split: public LB on 35% of the test data, private on "roughly 65% of the test data (based on a random split)" (overview paper). All-`nocall` baseline: private 0.4799, public 0.5467; 686 teams scored above it (overview paper).
- Data (Data page): `train_short_audio` = short recordings of individual bird calls from xeno-canto, "downsampled to 32 kHz where applicable to match the test set audio", ogg; `train_soundscapes` = recordings "roughly ten minutes long", comparable to test, from two of the test locations; `test_soundscapes` = "approximately 80 recordings", roughly 10 minutes each, ogg; file names include the recording date; folder also has site name and approximate coordinates. `train_metadata.csv` gives primary_label, recordist, latitude/longitude, date, filename (also secondary labels, rating per the writeups). Sizes from the overview paper: "more than 60,000 (high-quality, focal) recordings covering 397 species", max 500 recordings per species, nine species with fewer than 25 recordings; 20 x 10-minute validation soundscapes (COR, SSW only); 80 hidden 10-minute test soundscapes from COL, COR, SNE, SSW (overview paper). The 2nd-place paper says "around 63, 000 short recordings" (paper-134).
- Code competition (Code Requirements page): CPU notebook <= 9 hours, GPU notebook <= 3 hours, internet disabled, "Freely & publicly available external data is allowed, including pre-trained models", output `submission.csv`.
- Daily submissions cap: 2 (API).
- External data rule: allowed if free and public (Code Requirements page). The Data page adds "we expect there is no benefit to looking for more on xenocanto.org".
- Associated conference: LifeCLEF 2021, Bucharest, September 21-24, 2021; working notes deadline June 11, 2021 (Timeline page).

### Final private leaderboard, top 10
| Rank | Team | Private | Public rank | Writeup |
|---|---|---|---|---|
| 1 | Dr.北村の愉快な仲間たち | 0.6932 | 17 | 243304 (quick) + 243927 (detailed) + CLEF paper-136 |
| 2 | new baseline | 0.6893 | 3 | 243463 + CLEF paper-134 |
| 3 | Shiro | 0.6891 | 4 | 245708 |
| 4 | Third time's the charm. | 0.6864 | 6 | 243293 |
| 5 | Kramarenko Vladislav | 0.6820 | 7 | 243351 |
| 6 | Ray | 0.6790 | 21 | 244270 |
| 7 | BORB | 0.6788 | 8 | 243473 (post-processing only) |
| 8 | KDL | 0.6778 | 10 | 243756 |
| 9 | tezdhar | 0.6751 | 1 | 243324 |
| 10 | Ed and Satoru | 0.6738 | 13 | no Kaggle writeup found; CLEF paper-131 (Conde et al.) |

Shake-up: the winner was only 17th on public and 6th place jumped from 21st, while the public-LB leader (tezdhar) finished 9th and the public 2nd (CPMP) fell to 11th; 2nd to 5th moved little (public 3, 4, 6, 7). The top 10 private scores sit within 0.0194 of each other (overview paper: "within only 2% difference in score").

### Writeups found
24 writeups found (19 LB-linked Kaggle writeups plus 5 extra forum posts), plus 9 CLEF 2021 working notes (listed in their own subsection below).

| Rank | Team | URL | Key idea (one line) |
|---|---|---|---|
| 1 | Dr.北村の愉快な仲間たち | https://www.kaggle.com/competitions/birdclef-2021/writeups/dr-1st-place-quick-solution | 3 stages: freefield1010 nocall detector, CNN on short audio with nocall-weighted labels, LightGBM over top-5 candidates + metadata |
| 1 (extra) | Dr.北村の愉快な仲間たち (startjapan) | https://www.kaggle.com/competitions/birdclef-2021/discussion/243927 | Detailed version: audio task turned into a "table competition", ternary-search threshold, "nocall injection" |
| 2 | new baseline | https://www.kaggle.com/competitions/birdclef-2021/writeups/new-baseline-2nd-place-solution | 30 s crops reshaped into 6 x 5 s, rating-weighted loss, mixup within/between recordings, percentile thresholding, bootstrapped CV-3 |
| 3 | Shiro | https://www.kaggle.com/competitions/birdclef-2021/writeups/shiro-3rd-place-submission | SED on 20 s clips (4 x 5 s), attention over segments, double threshold clip-level AND segment-level, 18 checkpoints |
| 4 | Third time's the charm. | https://www.kaggle.com/competitions/birdclef-2021/writeups/third-time-s-the-charm-4th-place-solution | SED inference with 30 s context cropped to 5 s, 30 s/5 s double threshold, site (450 m) and month masks |
| 5 | Kramarenko Vladislav | https://www.kaggle.com/competitions/birdclef-2021/writeups/kramarenko-vladislav-5th-place-solution | His Cornell 2nd-place code switched to SED, power-contrast and high-frequency-fade augmentations, geometric+power ensemble |
| 6 | Ray | https://www.kaggle.com/competitions/birdclef-2021/writeups/ray-6th-place-solution | DenseNet SED on 30 s clips, per-model threshold grid search, voting ensemble |
| 7 | BORB | https://www.kaggle.com/competitions/birdclef-2021/writeups/borb-one-trick-that-can-give-you-a-bronze-medal-or | Post-processing: lower a bird's threshold in a file once it is confidently detected (optuna-tuned) |
| 8 | KDL | https://www.kaggle.com/competitions/birdclef-2021/writeups/kdl-8th-place-writeup | 29 EfficientNet/EfficientNetV2 SED models, 40 s inference chunks, call + nocall thresholds |
| 9 | tezdhar | https://www.kaggle.com/competitions/birdclef-2021/writeups/tezdhar-9th-place-solution | Diverse 5-7 s CNN ensemble, hand-written rule over file/day max probabilities and location counts |
| 11 | CPMP | https://www.kaggle.com/competitions/birdclef-2021/writeups/cpmp-my-journey-11th-solution-with-code | EfficientNet-B3 baseline + "STFT Transformer" (DeiT on spectrogram time slices); 0.54 nocall-weighted CV |
| 12 | Jan Schlüter | https://www.kaggle.com/competitions/birdclef-2021/writeups/jan-schl-ter-12th-place-in-one-shot | PANNs Cnn14 SED ensemble, 30 s species set then 5 s low threshold, greedy model selection |
| 18 | Just do it (Iafoss part) | https://www.kaggle.com/competitions/birdclef-2021/writeups/just-do-it-part-of-the-18th-place-solution-iafoss- | Sequence model with self-attention, LSE pooling, Train-Segment-Shift pseudo labels, Rainforest noise |
| 18 (extra) | Just do it (Naoism part) | https://www.kaggle.com/competitions/birdclef-2021/discussion/243671 | ResNeSt50d, hand-labelled nocall and human-voice ranges, 3-audio mixup, 1.3x file-level boost |
| 22 | IN CV WE TRUST!!!! | https://www.kaggle.com/competitions/birdclef-2021/writeups/in-cv-we-trust-22nd-place-solution | Weighted ensemble of 3 model groups, rating-weighted loss, threshold PP |
| 22 (extra) | IN CV WE TRUST!!!! (jaideepvalani) | https://www.kaggle.com/competitions/birdclef-2021/discussion/243349 | Public-LB 9th outline: kkiller baseline + vlomme noise/mixup, secondary label weight 0.33 to 0.2, PP lifted ensemble 0.72 to 0.78 public |
| 39 | Titans | https://www.kaggle.com/competitions/birdclef-2021/writeups/titans-learnings-from-the-competition-39th-place-s | Delta stacking, RMS cropping, NFNet-L0 + ResNeXt50 on 7 s mels |
| 40 | Mocking Bird | https://www.kaggle.com/competitions/birdclef-2021/writeups/mocking-bird-42-solution-with-code | kkiller pipeline, secondary label 0.3, uber h3 geo cells to filter birds |
| 47 | fffrrt | https://www.kaggle.com/competitions/birdclef-2021/writeups/fffrrt-49-place-solution-meh-models-0-04-0-05-priv | Normalized ensemble, grhowl FP removal, distance+time post-processing worth "+0.04-0.05" private |
| 66 | teyo | https://www.kaggle.com/competitions/birdclef-2021/writeups/teyo-68-place-solution | rexnet_200 + voting, post-processing took LB 0.65 to 0.70 |
| 76 | CSB | https://www.kaggle.com/competitions/birdclef-2021/writeups/csb-secondary-labels-are-effective-for-bronze-meda | kkiller baseline + secondary labels at 0.5 |
| 87 | Omastar | https://www.kaggle.com/competitions/birdclef-2021/writeups/omastar-87th-solution | 65 models (13 types x 5 folds), 6 s inference clips |
| n/a | (host) addisonhoward | https://www.kaggle.com/competitions/birdclef-2021/discussion/243557 | Host recap: participation stats, curated list of writeups and notebooks |
| n/a | vladimirsydor | https://www.kaggle.com/competitions/birdclef-2021/discussion/243294 | Question on public/private split logic (site imbalance); no answer in file |

### Decision log, 1st place (Dr.北村の愉快な仲間たち)
Sources: quick writeup 243304, detailed writeup 243927, CLEF paper-136 (Murakami, Tanaka, Nishimori). Rows sourced from the paper are marked (paper).

| Step | Kind | What | Quote from writeup (verbatim, short) | CV / LB numbers |
|---|---|---|---|---|
| 1 | Observation | Measured nocall share by submitting all-nocall | "The results were 0.637 for train_soundscapes and 0.54 for Public LB." | nocall share 0.637 train_soundscapes, 0.54 public; 2020 comp 0.577 public / 0.544 private |
| 2 | Hypothesis | Nocall detection and species ID are different tasks | "we speculated that the difference between birdcalls by bird species and the difference between birds singing and nocall might be qualitatively different" | not stated |
| 3 | Experiment | Hard-gate nocalls with the detector, then classify the rest | "use the nocall detector to eliminate nocalls for sure, and then predict some birds with nocall labels disabled for the rest, but this did not work" | not stated |
| 4 | Decision | Soft-weight weak labels with the detector's call probability | "multiplying the call probabilities obtained from the nocall detector by the labels of train_short_audio. This worked well." | nocall detector 5-fold accuracy 0.89857 (paper) |
| 5 | Decision (paper) | Secondary labels down-weighted and label smoothing | "we used a value of 0.6 times the predicted value of the nocall detector as the target" (paper) | smoothing to max 0.995 / min 0.0025 (paper) |
| 6 | Decision | Turn the audio problem into a tabular one: top-5 candidates per frame + metadata + neighbour-frame probabilities into LightGBM | "we created another table competition by ourselves" | N = 5 candidates |
| 7 | Evidence (paper) | 10 ResNeSt50 stage-2 models averaged | "The F1 score, calculated as the simple average of the predictions of the models from M1 to M10, was 0.788." (paper) | single models 0.737 to 0.757 on train_soundscapes; average 0.788 (paper) |
| 8 | Experiment | Threshold under a reduced nocall ratio (54%) | "the conclusion was that the threshold did not change much" | quick writeup: "it was better not to change it" |
| 9 | Decision | Nocall injection: add `nocall` to likely-empty rows even when birds are predicted | "We called this nocall injection." | CV 0.833286 after threshold, 0.837063 after nocall injection (paper) |
| 10 | Evidence | Inference cost | "we used only 15 minutes out of the 3-hour time limit" | private 0.6932; public 0.7620 per paper-136, but 0.7736 per overview paper and paper-134 table (discrepancy, UNVERIFIED which is right) |

Pipeline summary (1st): Stage 1 nocall detector: ResNeXt50 trained on freefield1010 (5,755 no-bird / 1,935 bird segments, first 7 s of each 10 s clip) with image augmentations (flip, normalization, JPEG compression), Adam + cosine warm restarts (paper). Front end: mel spectrograms precomputed to disk, 32 kHz audio, 128 mels, 0 to 16000 Hz, FFT window 3200, hop 800, 7 s segments giving 128x281 images (paper). Stage 2: ResNeSt50 multilabel classifier ("backbone was resnest" in the detailed writeup; the overview paper says ResNet50, which conflicts with paper-136), trained on 7 s segments of train_short_audio (first 10 segments of long files), mixup (alpha 0.5 or 5.0), batch 100, Adam + cosine annealing, labels multiplied by nocall-detector output, secondary labels at 0.6 x detector output, label smoothing 0.0025/0.995, some models add freefield1010 and BirdCLEF2020 validation nocall segments with all-zero targets, some use StratifiedGroupKFold by author; checkpoint chosen by row-wise F1 on train_soundscapes (paper). Ensemble of 10 ResNeSt50 (quick writeup: "The number of models used in the final submission was 10."). Stage 3: LightGBM binary classifier over the top 5 candidates per frame, features include year, month, sum/mean/max prob, prev/next 1 to 6 frame probabilities, rank, latitude, longitude, bird_id, seconds, num_appear, site_num_appear, site_appear_ratio, prob_diff; trained on short-audio OOF predictions from one stage-2 model (M4), labels = intersection of candidate set and primary/secondary labels, zeroed when the detector says no bird (detailed writeup, paper). Post-processing: one global threshold by ternary search on train_soundscapes, then nocall injection (also tuned by ternary search). Pseudo-labelling: none stated beyond detector-weighted labels. Compute: Colab Pro for all three members; Tesla P100/V100, ResNeSt50 6-7 min per epoch on P100 (paper); submission about 15 minutes. Code: https://github.com/namakemono/kaggle-birdclef-2021.

### Decision log, 2nd place (new baseline)
Sources: writeup 243463 and CLEF paper-134 (Henkel, Pfeiffer, Singer). Rows sourced from the paper are marked (paper).

| Step | Kind | What | Quote from writeup (verbatim, short) | CV / LB numbers |
|---|---|---|---|---|
| 1 | Observation | Full-soundscape CV is inflated by 3 bird-free files | "if you evaluate on full soundscapes, the validation F1 score is significantly higher than on LB" | full CV close to 0.84 |
| 2 | Decision | Drop the 3 empty files and bootstrap 80% then 65% subsets | "let’s call it CV-3 (~0.81)" | k=10 x j=50 = 500 subsets |
| 3 | Hypothesis | Long crops cover weak labels | "30 seconds was beneficial as we do not know where the labels are (weak labels)" | not stated |
| 4 | Observation | Hard thresholds drift whenever the blend changes | "choosing hard thresholds can be problematic when you introduce new blends to your solution" | not stated |
| 5 | Decision | Percentile-based threshold over flattened predictions | "we decided to move to a percentile based thresholding approach" | percentile 0.9987 on CV-3; public optimum around 0.9980 |
| 6 | Experiment | Final pair: 0.9981 vs gamble 0.9973 | "The better sub was clearly 0.9981" | writeup: a slightly higher percentile could have given "a potential first place" |
| 7 | Evidence (paper) | Bootstrapped CV-3 and ensemble scores | "our final ensemble exhibits the best local validation score, best public LB score, and best private LB score" (paper) | bootstrap mean 0.800, median 0.801, min 0.706, max 0.906, std 0.0365; ensemble CV 0.8000 / public 0.7998 / private 0.6893 (paper) |
| 8 | Experiment | TTA and pseudo tagging | "One thing to note is TTA which we could not make work." | pseudo tagging also "could not improve our blends" |

Pipeline summary (2nd): Bird classifier: ImageNet-pretrained timm backbones resnet34, tf_efficientnetv2_s_in21k, tf_efficientnetv2_m_in21k, eca_nfnet_l0. Front end: mel spectrogram on GPU with torchaudio, mixed precision; two settings (paper Table 1): S1 window 1024, hop 320, fmin 50, fmax 14000, 256 mel bins, power 2, top_db 80; S2 window 2048, hop 512, fmin 16, fmax 16386, 64 mel bins, power 2, top_db None. Input: random 30 s crop reshaped to 6 x 5 s parts through the backbone, re-concatenated to 30 s, then pooling over time and frequency (the paper specifies GeM pooling) and a one-layer head; inference on 5 s snippets directly. Labels: union of primary and secondary labels; loss weighted by rating/max(ratings); one-sided label smoothing adding 0.01 to 0.025 on negatives (paper). Loss: BCE, Adam, cosine annealing, 11 to 20 epochs, batch 16 to 32 (paper). Augmentation: mixup between recordings (up to two times, paper) and within a recording across the six 5 s parts, plus no-bird background noise from freefield, 3 empty files of this year's validation set and past-years validation 30 s crops. Binary bird/no-bird classifier: seresnext26t_32x4d and tf_efficientnet_b0_ns, SED-like with mean + attention pooling, trained on freefield1010, warblrb10k, BirdVox-DCASE-20k 10 s clips; 15 binary models averaged; adjustment p_bird = p_bird x (1 + p_binary x 0.8) (paper). Post-processing: file-level probability boost from average prediction, neighbour smoothing, space/time metadata removal, percentile threshold 0.9981. Ensemble: 9 models x 6 seeds, simple mean; kernel ran about 1 hour of 3. Pseudo-labelling: tried, not used. Best single model in paper Table 1: eca_nfnet_l0 public 0.7892 / private 0.6846; ch-12-v25g CV 0.7975 (paper). Code: https://github.com/ChristofHenkel/kaggle-birdclef2021-2nd-place (paper).

### Decision log, 3rd place (Shiro)
| Step | Kind | What | Quote from writeup (verbatim, short) | CV / LB numbers |
|---|---|---|---|---|
| 1 | Observation | Training labels are clip-level, test is 5 s segment-level | "there is a gap, between the label given to the model during training (sample level) and during inference (5-second segment-level)" | not stated |
| 2 | Hypothesis | Short training clips add label noise | "training on small clip will introduce noise to our training." | not stated |
| 3 | Decision | Train on 20 s clips split into 4 x 5 s spectrograms, attention block over segments for the clip-level loss | "for a clip of 20 seconds, 4 spectrograms will be generated" | not stated |
| 4 | Decision | Label smoothing for residual noise | "I use label smoothing of 0.05 as the label was still noisy." | not stated |
| 5 | Decision | Checkpoint selection metric | "The metric used to select best checkpoint is the PR auc" | not stated |
| 6 | Decision | Double threshold: segment max-over-timesteps (t1) AND clip-level (t2) | "if the bird also appeared in the ensembling's final prediction (based on a threshold t2)" | thresholds not stated |
| 7 | Experiment / Evidence | Augmentation | "mixup (signal and spectrogram worked)" | no CV or LB numbers stated; private 0.6891 (LB), public 0.7919 (paper-134 Table 2) |

Pipeline summary (3rd): Model: SED backbone from timm (SeResNet50, EfficientNet B2 to B7) with two outputs, per-5 s-segment classification and per-timestep classification; an attention block over the (BS, 4, num_class) segment outputs gives the 20 s clip prediction used for training. Front end: 20 s clips cut into 5 s segments, mel spectrogram per segment with torchlibrosa; sample rate and mel parameters not stated. Loss: "cross entropy loss" on the clip-level output, label smoothing 0.05. Augmentation: mixup on signal and spectrogram. Label handling: secondary labels not stated. Pseudo-labelling: not stated. Inference: per segment, max over timesteps; two ensembles (clip-level and segment-max), a bird is kept only if it passes t1 on the segment ensemble and t2 on the clip ensemble. Ensemble: 18 checkpoints over CNN types and folds, not all 5 folds trained ("because of hardware issues"), averaged by CNN type. Compute: GTX 1080TI + Colab.

### Per-writeup technique blocks (ranks 1-10)

#### 1. Dr.北村の愉快な仲間たち, quick solution (https://www.kaggle.com/competitions/birdclef-2021/writeups/dr-1st-place-quick-solution)
- Front end: "melspectrogram" (parameters not stated in this post; paper-136: 128 mels, 0 to 16000 Hz, FFT window 3200, hop 800, 7 s segments).
- Model / backbone: 1st stage nocall classifier trained on freefield1010; 2nd stage bird classifier based on kkiller's notebook (backbone not stated in this post); 3rd stage lightgbm.
- Head / pooling: not stated.
- Label handling: "The short audio has noisy labels, so we used the results of the 1st stage to weight the labels."
- Loss: not stated.
- Augmentations: not stated.
- Training schedule: train sound scapes used as validation for stages 2 and 3; stage 3 trained on short audio only.
- Pseudo-labelling: not stated.
- Inference: 5 candidates per frame from stage 2 plus metadata into lightgbm; threshold by Ternary search; two final subs (nocall share unchanged vs reduced to 54%), "it was better not to change it"; 10 models in the final submission.
- Reported effects: not stated.
- What did not work: reducing the nocall percentage to 54% for threshold choice.
- Compute: "All three of us used Colab Pro as our main machine."

#### 1 (extra). Dr.北村の愉快な仲間たち, detailed solution by startjapan (https://www.kaggle.com/competitions/birdclef-2021/discussion/243927)
- Front end: melspectrograms (parameters not stated in this post).
- Model / backbone: binary nocall detector on melspectrograms; multilabel classifier "backbone was resnest"; lightGBM for the table stage.
- Head / pooling: not stated.
- Label handling: call probabilities from the nocall detector multiplied into the train_short_audio labels; for the table data, candidates in the primary/secondary set get label 1, others 0, and all candidates 0 if the nocall detector says birds are unlikely.
- Loss: not stated.
- Augmentations: nocall detector: "data augmentation for images" (not specified).
- Training schedule: nocall detector input = freefield1010 "because the data from train_soundscapes was not enough".
- Pseudo-labelling: not stated (relabelling via table targets only).
- Inference: top N candidates per frame; features year, month, sum_prob, mean_prob, max_prob, prev_prob to prev6_prob, prob, next_prob to next6_prob, rank, latitude, longitude, bird_id, seconds, num_appear, site_num_appear, site_appear_ratio, prob_diff; threshold by ternary search on train_soundscapes; "nocall injection" (add nocall to rows likely to be nocall even when birds are predicted); "we used only 15 minutes out of the 3-hour time limit".
- Reported effects: nocall share: 0.637 train_soundscapes, 0.54 Public LB (2020: 0.577 Public, 0.544 Private); nocall injection "the score increased" (no number in post; paper-136: CV 0.833286 -> 0.837063).
- What did not work: removing nocalls first with the detector then predicting birds ("this did not work"); threshold under reduced nocall percentage ("did not change much").
- Compute: Colab Pro (stated as "compete based on colab pro").

#### 2. new baseline (https://www.kaggle.com/competitions/birdclef-2021/writeups/new-baseline-2nd-place-solution)
- Front end: mel spec on GPU with torchaudio; 30 sec random crops of train_short reshaped into 6x 5sec parts; n_fft/hop/n_mels not stated in the writeup (paper-134 S1: window 1024, hop 320, fmin 50, fmax 14000, 256 mel bins; S2: window 2048, hop 512, fmin 16, fmax 16386, 64 mel bins).
- Model / backbone: timm backbones resnet34, tf_efficientnetv2_s_in21k, tf_efficientnetv2_m_in21k, eca_nfnet_l0; binary bird/no-bird classifier "very similar to SED model" with seresnext26t_32x4d, tf_efficientnet_b0_ns.
- Head / pooling: "simple pooling of time and frequency dimension" then "a simple one layer head" (398 bird classes per writeup).
- Label handling: "We naively used the union of primary and secondary label as target"; sample weight rating/max(ratings); label smoothing.
- Loss: BCE.
- Augmentations: no-bird background noise (no-call parts of this year's validation set and past years data); mixup between recordings and within a recording across 5 sec parts, with labels and sample weights weighted accordingly; done on GPU.
- Training schedule: Adam, cosine annealing, mixed precision; trained only on short clips, evaluated on train soundscapes (one validation set); CV-3 drops 3 no-call songs; bootstrap k=10 x 80% then j=50 x 65% (500 subsets).
- Pseudo-labelling: "we tried to explore pseudo tagging in different versions, but also could not improve our blends".
- Inference: 5sec snippets; percentile thresholding `np.percentile(y_preds.flatten(), 0.9987)` on CV-3; final 0.9981 and gamble 0.9973; post-processing: file-level boost by average probability, neighbour smoothing, binary-model adjustment, space/time removal; 9 models x 6 seeds, simple mean; kernel "approximately 1h".
- Reported effects: full-soundscape CV "close to 0.84", CV-3 "~0.81"; public optimum percentile "around 0.9980"; 0.9981 "clearly" beat 0.9973.
- What did not work: TTA; pseudo tagging.
- Compute: not stated (neptune.ai logging, github).

#### 3. Shiro (https://www.kaggle.com/competitions/birdclef-2021/writeups/shiro-3rd-place-submission)
- Front end: clip of 20 seconds divided into 5-second segments, mel-spectrogram per segment with torchlibrosa; sample rate, n_fft, hop, n_mels not stated.
- Model / backbone: SED backbone from timm: seresnet50, EfficientNetB2, EfficientNetB3 (also EfficientNetB4 to B7, SeResNet50 listed); pretrained weights not stated.
- Head / pooling: two outputs (per-segment, per-timestep); attention block over (BS, 4, num_class) gives clip-level output; inference takes max over timesteps.
- Label handling: weak clip labels; label smoothing 0.05; secondary labels not stated.
- Loss: "cross entropy loss" on attention output.
- Augmentations: "mixup (signal and spectrogram worked)".
- Training schedule: 5-folds intended, not all folds trained ("hardware issues"); checkpoint by PR auc averaged over classes.
- Pseudo-labelling: not stated.
- Inference: ensemble per CNN type; two ensembles (20 sec clip-level, max timestep segment); keep a bird if above t1 on segment and t2 on clip; 18 checkpoints.
- Reported effects: not stated.
- What did not work: not stated.
- Compute: "GTX 1080TI + Colab".

#### 4. Third time's the charm. (https://www.kaggle.com/competitions/birdclef-2021/writeups/third-time-s-the-charm-4th-place-solution)
- Front end: TorchAudio MelSpectrogram 32000, n_mels=128, f_min=20, n_fft=2048, hop_length=512, normalized=True; AmplitudeToDB(top_db=80.0); per-image normalisation; training length "max 30s, min 10s" set so batchsize is 36.
- Model / backbone: SED model as in @hidehisaarai1213's kernel, "various backbones" (not named); pretrained not stated.
- Head / pooling: SED attention (`clipwise_pred`, `framewise_logit`, `time_att`); attention module finetuned on 30s segments for 10 additional epochs.
- Label handling: secondary label used; "soft labels such as 0.5 did not work".
- Loss: `bce_with_logits(torch.logit(clipwise_pred), target) + 0.5 * bce_with_logits((framewise_logit.max(1)[0], target)`.
- Augmentations: gaussian, uniform, pink noise on waveform; Mixup on logmelspec with probability 0.2~0.5, alpha=0.8.
- Training schedule: 40~50 epochs; checkpoint with smallest oof loss.
- Pseudo-labelling: per-file relabeling with clipwise_pred threshold = 0.2; framewise_pred/time_att from whole file cropped to training period; PL only for files without secondary_label; if PL below 0.05, primary and secondary labels set to 0 with probability 0.1.
- Inference: 30s segment with the 5s target in the centre, crop framewise preds and attention; `((clipwise_pred_30s > high_threshold) + (clipwise_pred_5s > low_threshold)) >= 2` with 0.05 and 0.025 via `scipy.optimize.dual_annealing`; simple average; site mask (450 meters, COR and COL merged) and month mask; thresholds quadrupled for some rare classes; ensemble "Max 62model (Best private: 47model)".
- Reported effects: PL: single models "about 0.01"; global-information inference: "about 0.03" train_soundscape and public LB; double thresholding: "0.03"; location/date PP: "less than 0.01"; LB probe: bird 0.71->0.64, site 0.71->0.58.
- What did not work: soft secondary labels (0.5); hard voting (score "did not change much"); PL did not help the train_soundscape ensemble score.
- Compute: not stated.

#### 5. Kramarenko Vladislav (https://www.kaggle.com/competitions/birdclef-2021/writeups/kramarenko-vladislav-5th-place-solution)
- Front end: log-melspectrograms, n_fft = 1536, sr = 21952, hop_length = 245, n_mels = 224, len_chack 448, image_size = 224 * 448, 5 seconds.
- Model / backbone: sed_resnet50, sed_resnest50, sed _efficientnet-b0; pretrained not stated.
- Head / pooling: SED (clipwise_output and segmentwise_output_max).
- Label handling: main birds 1, background birds 0.3.
- Loss: `(BCEWithLogitsLoss(clipwise_output) + BCEWithLogitsLoss(segmentwise_output_max))/2`.
- Augmentations: image raised to a power 0.5 to 3; slight speed up/slow down; sounds without birds (rain, noise, conversations); white, pink, band noise; upper frequencies lowered with probability 0.5.
- Training schedule: 20-40 epochs; metrics only on train_soundscapes.
- Pseudo-labelling: not stated.
- Inference: raise a bird's probability over the whole file if seen in a segment; ensemble = mean of geometric mean and `(mean(proba**2))**(1/2)`; 14 models; region filter.
- Reported effects: SED "+1%"; lowered threshold "+1%"; region-only birds "+0%"; ensemble averaging "+1%"; more noise "increases recall, but reduces precision".
- What did not work: "other approaches didn't work" (unspecified).
- Compute: "24 hours on gtx1060".

#### 6. Ray (https://www.kaggle.com/competitions/birdclef-2021/writeups/ray-6th-place-solution)
- Front end: n_fft=1024, sr=32000, hop_length=320, n_mels=64; 30-second clips for training and inference.
- Model / backbone: SED with DenseNet backbone; pretrained not stated.
- Head / pooling: SED (as hidehisaarai1213 / taggatle).
- Label handling: "Secondary labels are treated the same as the primary label."
- Loss: BCEloss.
- Augmentations: Gaussian Noise, Gaussian SNR, Gain, Pink Noise, environment noise (rain, insect, etc), nocall segments from training soundscapes, SpecAugment, mixup.
- Training schedule: not stated.
- Pseudo-labelling: not stated.
- Inference: per-model threshold grid search; voting ensemble, recall-leaning thresholds and vote limit chosen on training soundscapes; geographic restriction.
- Reported effects: geographic restriction "improved the score a little bit".
- What did not work: not stated.
- Compute: not stated.

#### 7. BORB (https://www.kaggle.com/competitions/birdclef-2021/writeups/borb-one-trick-that-can-give-you-a-bronze-medal-or)
- Front end, model, head, labels, loss, augmentations, training schedule, pseudo-labelling: not stated (post covers post-processing only).
- Inference: triplex's rule: thr_median initial, thr_high for confident prediction, lower to thr_low for that bird in the same file; thresholds tuned with optuna on CV; location variant: distance to COL, COR, SNE, SSW and month, raise thresholds for birds not present within 360km in that month.
- Reported effects: kkiller's public inference notebook 0.55 -> 0.62 private ("+0.07"); location: "-0.01 on public leaderboard" but "our best submission is 0.68 with location processing".
- What did not work: location PP was not selected because of public LB.
- Compute: not stated.

#### 8. KDL (https://www.kaggle.com/competitions/birdclef-2021/writeups/kdl-8th-place-writeup)
- Front end: torchaudio log-melspectrogram, n_fft=2048, sr=32000, hop_length=512, n_mels=256 (two models n_mels=320); 20s or 5s training chunks.
- Model / backbone: 29 models, EfficientNet and EfficientNet V2 families; pretrained not stated.
- Head / pooling: SED heads as in hidehisaarai1213's public notebook.
- Label handling: secondary_labels with primary_label, weighted the same.
- Loss: BCEFocal2WayLoss.
- Augmentations: Gaussian Noise, Pink Noise, Volume Control; PitchShift in a few models; mixup works but not used in final models.
- Training schedule: validation overall_f1 = 0.54 * nocall_f1 + 0.46 * call_f1; other settings not stated.
- Pseudo-labelling: 2stage: OOF soft pseudo-labels on the whole training set used to mask the loss for some classes.
- Inference: 40s chunks, overlapping predictions (0s - 40s then 20s - 60s) as TTA; weighted blend with optuna weights searched jointly with call and nocall thresholds (grid search); rule-based site mask.
- Reported effects: not stated as numbers.
- What did not work: many backbones and augmentations; other secondary_label schemes; location OHE; location-wise models.
- Compute: not stated.

#### 9. tezdhar (https://www.kaggle.com/competitions/birdclef-2021/writeups/tezdhar-9th-place-solution)
- Front end: 5-7 second clips; melspecs with hop_length 200 and 320; melspecs raised to different powers per model; other parameters not stated.
- Model / backbone: resnest50, efficientnetb0, densenet121; pretrained not stated.
- Head / pooling: "Simple sum/mean over seems to work best".
- Label handling: lower weight to secondary labels.
- Loss: not stated.
- Augmentations: white noise, pink noise, band noise, nocall clips (as @vlomme); modified mixup like last year's 1st and 3rd.
- Training schedule: not stated.
- Pseudo-labelling: not stated.
- Inference: custom rule `p1 * a1 + np.clip(p2, 0, t1) * a2 + ...` over 5s probability, whole-clip max and average, train_metadata counts within +/- x deg, whole-day max; test soundscape width squeezed by 2-5%.
- Reported effects: not stated as numbers.
- What did not work: meta estimator (LightGBM, RandomForest, LogisticRegression); common-name extra label; attentions on feature map; effcientnet-b2/b4; manual labelling of rare birds into 10s clips; class balancing.
- Compute: not stated.

#### 10. Ed and Satoru (no Kaggle writeup; CLEF paper-131, https://ceur-ws.org/Vol-2936/paper-131.pdf)
- Front end: librosa mel spectrograms, 7 seconds with overlap, sample rate 32.000, 128 mels, 0 Hz to 16000 Hz, n-fft 3200, hop-length "80" as printed (paper-131); Cornell 2020 data added (1300 extra audio files); weak/no-signal spectrograms removed and treated as noise.
- Model / backbone: ResNeSt-50, ResNeSt-101, ResNeXt-50_32x4d, SeResNet-50, DenseNet-121, EfficientNet-B0 trained here; plus Cornell 2020 1st place (14 PANN DenseNet-121 with attention) and 2nd place (ResNet-50, EfficientNet-B0) models; overview: 13 models.
- Head / pooling: not stated (UNVERIFIED).
- Label handling: Label Smoothing; nocall confidence = 1 - max(calibrated confidence).
- Loss: not stated beyond label smoothing (UNVERIFIED).
- Augmentations: in order: mixing of images (2 or 3 overlapped), Random Power, White noise, Pink Noise, Bandpass noise, Lower the upper frequencies.
- Training schedule: 60 epochs, batch size 64, Adam, cosine annealing base LR 0.001, 5 stratified folds; validation HNVS = 0.63 x nocall F1 + 0.37 x call F1 (and an LNVS variant).
- Pseudo-labelling: not stated.
- Inference: second-stage logistic regression then SVM on (clip, 5-second frame, bird) tuples with frame features RM3, RM9 and clip features; drop (bird, site) pairs with minimum haversine distance > 100, frames with ensemble prob < 0.01, and Great Horned Owl, Plumbeous Pigeon; nocall threshold and per-bird threshold.
- Reported effects: second stage "0.005-0.007 boost on CV and public/private LB"; location features + SVM "+0.002"; site models lifted CV@0.54 for SNE & SSW "from 0.69 to 0.75".
- What did not work: "bigger architectures did not necessarily provide better results".
- Compute: RTX-2070 8 GB; 15 to 34 min per epoch by architecture (Table 1).

### Per-writeup technique blocks (rank > 10)

#### 11. CPMP (https://www.kaggle.com/competitions/birdclef-2021/writeups/cpmp-my-journey-11th-solution-with-code)
- Front end: mel spectrograms of first and last 5 seconds; ViT inputs 384x384, 192x768, 256x576, and 196x576 time slices.
- Model / backbone: efficientnet b3 (5 folds); ViT and Deit (timm), position embeddings modified for new grids.
- Labels, loss, augmentations, pseudo-labelling, head: not stated.
- Training schedule: 5 folds, 2 seeds; CV score_all = 0.54 * score_nocall + (1 - 0.54) * score_birds.
- Inference: tuned rounding thresholds on soundscape; final blend Deit + baseline.
- Reported effects: first sub 0.69 public (0.60 private); thresholds 0.75 public (0.64 private); bagged x2 0.78 public (CV 0.76); 2 seeds x 5 folds 0.80 public (0.66 private); ViT grids 0.75 public (0.64 private); Deit alone 0.77 public / 0.66 private; final blend CV and public 0.80, private 0.67.
- What did not work: blending late ("hard to have a blending ensemble that beats all its individual component models"); 384x384 ViT "disappointing". Compute: not stated.

#### 12. Jan Schlüter (https://www.kaggle.com/competitions/birdclef-2021/writeups/jan-schl-ter-12th-place-in-one-shot)
- Front end: random 30-second crops; mel filterbank ending at 10 kHz or 15 kHz for vanilla/ResNet; PANN frontend "log(1 + 10^a * x)" with trainable a initialised to 5; optional median subtraction.
- Model / backbone: vanilla CNN, small ResNet, PANN's Cnn14 (pretrained PANNs), ResNet38 tried.
- Head / pooling: SED with log-mean-exp pooling (sharpness trainable per class or fixed 1.0); optional 8-fold multi-sample dropout.
- Label handling: foreground and background labels as binary targets, or background at 0.6; 1% background-only examples variant.
- Loss: binary targets (loss name not stated).
- Augmentations: bird-free background noise from two public datasets; pitch shift 5% via mel filterbank; magnitude warping of a by +/- 50%; lowering up to 50% of high frequencies by up to 50% magnitude.
- Training schedule: 27 models; soundscapes only for selection and thresholds.
- Inference: 30-second windows, 50% overlap, threshold 0.5 for species set; 5-second windows threshold 0.15 or 0.08; logit averaging; greedy pruning to 18 models; 6 seconds per 10-minute file on GTX 1080 Ti.
- Reported effects: six models 0.73, 0.71, 0.70, 0.70, 0.69, 0.67, bagged 0.760; 18-model 0.766, threshold 0.15->0.08 gives 0.773; public 0.7595 / private 0.6715; 6-model 0.7521 / 0.6663; max-pool for 5 s: 0.773->0.778, 11-model 0.785, would be 0.7709 public / 0.6761 private.
- What did not work: geocoordinate lists (60km), site-specific ensembles, distance-weighted loss, waveform-scaling TTA on ensembles; ResNet38 "really poor" on soundscapes. Compute: GTX 1080 Ti (inference stated).

#### 18. Just do it, Iafoss part (https://www.kaggle.com/competitions/birdclef-2021/writeups/just-do-it-part-of-the-18th-place-solution-iafoss-)
- Front end: n_ftt = 2048 ("n_ftt = 1024 are very susceptible to the domain shift"); 5s chunks for training; ~0.3s output stride.
- Model / backbone: ResNeXt50; frequency collapsed, multi-head self-attention over the sequence.
- Head / pooling: LSE pooling with temperature 5; extra LSE with -1 temperature to force sequence minimum to 0.
- Label handling: PL-based sampling; segmentation loss on high-confidence PL regions, masking low-confidence.
- Loss: "Focal loss, corrected to be suitable for soft labels".
- Augmentations: MixUp with max label, pink noise, external noise; Rainforest (rfcx) data as noise.
- Training schedule: Train-Segment-Shift: (1) clip-label training, (2) PL-guided sampling + segmentation loss, (3) domain shift accommodation.
- Pseudo-labelling: segmentation PL from step 1 used in steps 2 and 3.
- Inference: `p = 0.5*p0 + 0.25*p_r + 0.25*pl` with 2.5 s shifts; naoism's x1.3 file-level boost; weighted ensemble of 2 models.
- Reported effects: self-attention "0.01-0.02"; step 2 ~0.85 F1 CV short audio vs 0.67 CV soundscapes; soundscape noise + pink noise 0.7231/0.6401; Rainforest noise 0.7598/0.6486; ensemble 0.7471/0.6206 + 0.7598/0.6486 -> 0.7736/0.6605.
- What did not work: noise extracted from train soundscapes; long training segments learn "only easy sounds". Compute: not stated.

#### 18 (extra). Just do it, Naoism part (https://www.kaggle.com/competitions/birdclef-2021/discussion/243671)
- Front end: 5s chunks, crop start (0-2s shift) 20%, end 20%, random 60%; only train audio <= 60 s; spectrogram parameters not stated.
- Model / backbone: Resnest50d.
- Label handling: hand-labelled nocall ranges (only audio without secondary label and < 16 seconds) and "human voice" ranges cut out; secondary-label loss masked only during mixup.
- Augmentations: Gaussian noise; background noise (Cornell 2020 example_test_audio nocall parts, Rainforest data, pink noise); Modified Mixup extended to 3 audio: applied with 50% probability, 2audio 80%, 3audio 20%.
- Inference: powed average (p=2 or p=4); multiply class predictions by 1.3 or 1.35 within a recording; 2.5s shift ensembling.
- Reported effects: best single 5fold model 0.6206 (Private) / 0.7471 (Public).
- Not stated: head, loss, schedule, pseudo-labelling, what did not work, compute.

#### 22. IN CV WE TRUST!!!! (https://www.kaggle.com/competitions/birdclef-2021/writeups/in-cv-we-trust-22nd-place-solution)
- Front end: n_fft=2048, n_mels=128, hop_lengths = [375, 512, 878]; 5, 7, 10 sec crops (raw-audio models 10, 15 sec); 3 channels then single channel.
- Model / backbone: effnet-B0, regnetx, densenet121; CNNs on precomputed mels, CNNs with attention or dense head on raw audio, SED (teammate).
- Label handling: secondary labels; audio ratings as sample-wise loss weights.
- Loss: BCELogits & FocallLoss; Adam.
- Augmentations: pink + white noise, Time-Freq masking, Mixup / Mixor, multi-sample dropout.
- Training: 60+ experiments, mostly single fold; monitored f1 at 03,05,07, max_f1, precision, recall.
- Inference: weighted ensemble of 3 groups + threshold optimisation.
- What did not work: second stage on hot-slices, reduced classes ~300-330, deltas, random_power(), finetuning theoviel 2020 checkpoints, Iafoss-type model.
- Not stated: pseudo-labelling, numeric effects, compute.

#### 22 (extra). IN CV WE TRUST!!!!, public-LB 9th outline by jaideepvalani (https://www.kaggle.com/competitions/birdclef-2021/discussion/243349)
- Model / backbone: Densenet121, Resnest50d, Effnetb0, b1/b2, Mobile NetV3, Sed (b0/b1 with and without noise); kkiller baseline extended with vlomme's noise/mixup setup.
- Label handling: secondary labels at 0.33 to 0.2; label strength reduced by rating 2,3,4 in one model.
- Inference: post-processing (from tomohiroh) took ensembles "from mere 0.72 to hoping 0.78" (public); recall-friendly ensemble weights.
- Reported effects: differential per-class thresholds: train sc CV "F1-82", LB "77", best private 0.66 (not selected).
- Not stated: front end, head, loss, schedule, pseudo-labelling, compute; wanted but not tried: nocall class training, torch audiomentations, librosa features.

#### 39. Titans (https://www.kaggle.com/competitions/birdclef-2021/writeups/titans-learnings-from-the-competition-39th-place-s)
- Front end: saved 7 secs mel specs; delta stacking instead of 3x copies; RMS-based cropping.
- Model / backbone: Nfnet_l0 (5folds), 2 resnext50 (5folds), sigmoid-level ensemble + post-processing.
- What did not work: SED model (1 hour per epoch, 35 epochs), CPMP's begin/end cropping, Efficientnet family, 10/15 sec specs and different hop/frame sizes, vision transformers.
- Missed: audio-level transforms (precomputed mels); location/time metadata.
- Not stated: labels, loss, schedule, PL, numbers (best unselected sub 0.66 private), compute ("limited hardware").

#### 40. Mocking Bird (https://www.kaggle.com/competitions/birdclef-2021/writeups/mocking-bird-42-solution-with-code)
- Model / backbone: resnet34, resnet50, resnest50, resnext50_32x4d on kkiller's public datasets/code.
- Label handling: second label with prob 0.3.
- Inference: ensemble chosen on train_soundscapes f1; season and position filter with uber h3 cells ("0.01 improve").
- Reported effects: augmentations "less 0.01".
- What did not work: effientnet b0~b5.
- Not stated: front end, head, loss, schedule, PL, compute.

#### 47. fffrrt (https://www.kaggle.com/competitions/birdclef-2021/writeups/fffrrt-49-place-solution-meh-models-0-04-0-05-priv)
- Front end: pcen fmin=100, fmax=12000, fft = 1024, hop = 320; mel fmin=100, fmax=16000, fft = 1024, hop = 320; power cycled 1.0 to 3.0 until brightness > 20; 128x500 and 128x400 images; 5 second slices (random or first 20 seconds).
- Model / backbone: EfficientNet B2 (pcen and mel), Rexnet200; 6 models x 5-fold.
- Training: AdamW, ~15 epoch, LR 0.001 then 0.00015 then 0.00003; RTX 2060 Super, "at most one 5-fold a day".
- Inference: per-model normalization; 1 second step averaging; grhowl removal (FP/TP ratio); distance (n% closest samples, soft ~7 to ~2 degrees) and time PP; two safe thresholds.
- Reported effects: normalization "~0.02"; 1 s steps "~0.01"; extra models "~0.01"; grhowl "~0.015"; min distance "~0.005"; n% closest "~0.015"; gradual distance "~0.01"; time "~0.005"; with PP 0.63/0.68 vs 0.59/0.62 without.
- What did not work: SGD; ResNeSt; pseudolabeling, hand labeling, location/time features, other losses/augments.
- Not stated: head, loss.

#### 66. teyo (https://www.kaggle.com/competitions/birdclef-2021/writeups/teyo-68-place-solution)
- Front end: 5 seconds, torchlibrosa logmel to 3 channels with delta.
- Model / backbone: rexnet_200; ensemble densenet161, efficientnetv2_s, resnext50_32x4; final vote of 5 models.
- Augmentations: NoiseInjection, PinkNoise, RandomVolume, SpecAugmentation, Modified Mixup ("increase 0.02 in public LB").
- Training: StratifiedKFold 5 fold, CosineAnnealingWarmRestarts, 30 epochs, lr=1e-4, min_lr=1e-6, Adam, BCEWithLogitsLoss.
- Inference: 7-idea post-processing ("LB 0.65 -> 0.70"); hand labelling.
- What did not work: efficientnetb0-4, resnest50d; toda's ResNet18 SED with ESC50 noise, per-site models (1000 km, +/- 1 month, top 300 by rating), other-site nocall data (not used).
- Not stated: head, PL, compute.

#### 76. CSB (https://www.kaggle.com/competitions/birdclef-2021/writeups/csb-secondary-labels-are-effective-for-bronze-meda)
- Model: kkiller's public notebook baseline.
- Label handling: primary_label 0.995, secondary_labels 0.5 (0.7 or 0.995 same), others 0.0025.
- Inference: threshold optimal for train soundscapes.
- What did not work: noise, mixup augmentation, TTA.
- Not stated: everything else; private 0.6109 / public 0.6861 per post.

#### 87. Omastar (https://www.kaggle.com/competitions/birdclef-2021/writeups/omastar-87th-solution)
- Front end: 7sec or random 5~7sec training crops; 6sec inference clips.
- Model / backbone: 65 models (13 types x 5 folds): EfficientNet-v2 large/medium/b3, EfficientNet-b6/b4/b2/b0, ResNeSt50d x3, ResNet200d, DenseNet201, DenseNet121.
- Label handling: primary_label = 0.9, secondary_labels = 0.5, other = 0.01; BCEwithLogits.
- Training: StratifiedKFold 5fold, seeds 42, 46, LearningRate = 0.0008, CosineAnnealingLR, Mixup.
- Inference: threshold=0.2.
- What did not work: clip-length ensemble, typical augmentations, per-bird thresholds by frequency.
- Not stated: head, PL, compute.

#### extra. Kaggle host recap, "Leaderboard Finalized - Congratulations to the Winners; Recap" (https://www.kaggle.com/competitions/birdclef-2021/discussion/243557)
- No technical content. Facts: "1,004 participants on 816 teams", "9,307 submissions from 70 countries"; the leaderboard was cleaned and rule-violating teams disqualified. Index of solution posts (1st, 2nd, 3rd, 4th, 5th, 9th, 11th, 18th, 22nd, 39th, 42nd, 47th place links) and top notebooks.
- Not stated: any technique detail.

#### extra. vladimirsydor, "So what was Private and Public LB splitting logic?" (https://www.kaggle.com/competitions/birdclef-2021/discussion/243294)
- No technical content: a one-line question asking whether the public LB was dominated by `train_soundscapes` sites and the private LB by other sites. The opening post gives no answer (UNVERIFIED whether a host reply in the comments answered it).
- Not stated: any technique detail.

Blocks / writeups found: 24 / 24. Plus one block for rank 10 (Ed and Satoru), sourced from its CLEF paper, not a Kaggle writeup.

### Repos, papers and external links
- 1st: https://github.com/namakemono/kaggle-birdclef-2021 (full code); freefield1010 https://academictorrents.com/details/d247b92fa7b606e0914367c0839365499dd20121; pipeline image https://drive.google.com/uc?id=1teMrPuBoKeCEf5fFpxoNpzD4fi1IgyxX; detailed post https://www.kaggle.com/c/birdclef-2021/discussion/243927.
- 2nd: http://dcase.community/challenge2018/task-bird-audio-detection (binary datasets); https://pytorch.org/audio/stable/index.html; https://github.com/rwightman/pytorch-image-models; code https://github.com/ChristofHenkel/kaggle-birdclef2021-2nd-place and inference kernel https://www.kaggle.com/ilu000/2nd-place-birdclef2021-inference/ (both from paper-134).
- 3rd: https://github.com/rwightman/pytorch-image-models.
- 4th: https://github.com/tattaka/birdclef-2021; https://www.kaggle.com/tattaka/birdclef2021-submissions-pp-ave?scriptVersionId=64016465; https://www.kaggle.com/tattaka/make-month-and-site-mask; https://www.kaggle.com/hidehisaarai1213/pytorch-training-birdclef2021-starter.
- 5th: https://github.com/vlomme/Birdcall-Identification-competition; https://www.kaggle.com/c/birdsong-recognition/discussion/183269.
- 7th: https://www.kaggle.com/c/birdsong-recognition/discussion/183255; https://github.com/xins-yao/Kaggle_Birdcall_17th_solution/blob/master/inference.py.
- 8th: https://www.kaggle.com/hidehisaarai1213/birdclef2021-infer-between-chunk; https://www.kaggle.com/hidehisaarai1213/pytorch-inference-birdclef2021-starter.
- 10th: https://github.com/kumar-shubham-ml/kaggle-birdclef-2021 (paper-131).
- 11th: https://github.com/jfpuget/STFT_Transformer.
- 12th: https://github.com/qiuqiangkong/audioset_tagging_cnn; https://www.kaggle.com/c/birdclef-2021/discussion/230000.
- 18th: https://arxiv.org/pdf/1411.6228.pdf (LSE temperature); https://www.kaggle.com/c/rfcx-species-audio-detection/data; https://www.kaggle.com/c/birdsong-recognition/discussion/183199.
- 22nd: https://arxiv.org/abs/1905.09788 (multi-sample dropout); https://www.kaggle.com/jaideepvalani/lb2-pipeline-master-ensemble-noise-tta-new; https://www.kaggle.com/vlomme/surfin-bird-2nd-place.
- 40th: https://www.kaggle.com/kneroma/clean-fast-simple-bird-identifier-training-colab; https://www.kaggle.com/jt120lz/clean-fast-simple-bird-identifier-inference.
- 47th: https://www.kaggle.com/fffrrt/location-and-time-postprocessing-birdclef-2021.
- 66th: ESC50 and per-site datasets https://www.kaggle.com/takamichitoda/birdclef-ssw-max300 (and -sne, -cor, -col, nocall-each-site).
- 87th: https://www.kaggle.com/kneroma/clean-fast-simple-bird-identifier-inference.
- Host recap: https://www.kaggle.com/c/birdclef-2021/discussion/243557; Exploring the Data notebook https://www.kaggle.com/stefankahl/birdclef2021-exploring-the-data.

### CLEF 2021 working notes

#### Overview paper
Kahl, Denton, Klinck, Glotin, Goëau, Vellinga, Planqué, Joly, "Overview of BirdCLEF 2021: Bird call identification in soundscape recordings", CEUR-WS Vol-2936 paper-123, https://ceur-ws.org/Vol-2936/paper-123.pdf.
- Dataset: training data "more than 60,000 (high-quality, focal) recordings covering 397 species from two continents (North and South America)"; max 500 recordings per species ("only affected a dozen species"); "Nine species contained less than 25 recordings". In total "100 fully annotated 10-minute soundscapes". Hidden test: "80 soundscape recordings of 10-minute duration covering four distinct recording locations" (COL Colombia, COR Costa Rica, SNE Sierra Nevada California, SSW Sapsucker Woods Ithaca NY), recorded with SWIFT recorders; that is 800 minutes, about 13.3 hours (derived). Validation: "200 minutes (20x 10-minute recordings)", only COR and SSW. Per site: COL+COR 40 test recordings from Sep-Nov 2019 (COL test-only) plus 10 COR recordings for training/validation; SNE 20 test recordings (dawn chorus, May-August 2018 surveys); SSW 20 test recordings (Jan-Jun 2017 deployment) plus 10 validation.
- Evaluation: per-segment micro precision TP/(TP+FP), micro recall TP/(TP+FN), micro-F1 their harmonic mean, "The average across all (segment-wise) micro-F1 scores was used as the final metric"; `nocall` is an extra class. Private on "roughly 65% of the test data (based on a random split)", public 35%.
- Results as numbers: 1,004 participants, 70 countries, 816 teams, 9,307 runs. All-nocall baseline 0.4799 (public 0.5467); 686 teams above it. Best 0.6932 (public 0.7736); "the top 10 best-performing systems were within only 2% difference in score". Team scores quoted (private / public): Murakami et al. 0.6932 / 0.7736; Henkel et al. 0.6893 / 0.7998; Conde et al. 0.6738 / 0.7801; Puget 0.6736 / 0.8015 (best single transformer 0.6667 / 0.7569); Schlüter 0.6715 / 0.7595; Shugaev et al. 0.6605 / 0.7736; Das & Aggarwal 0.6179 / 0.6878; Sampathkumar & Kowerko 0.5890 / 0.6799.
- Per-species (top-15 submissions, species with >= 5 test observations, 92 species): Fox Sparrow (foxspa) mean F1 0.01, "all but one competitor scored 0"; Green-tailed Towhee (gnttow) mean 0.17, max 0.48; Steely-vented Hummingbird (stvhum2) max and mean 0.0, only 8 training recordings. If nocall were excluded, "The eight-place submission (Team KDL) had the best average F1 over species."
- Per-location (top-15): best on SSW (most nocall segments, most focal training data); drop "of 0.182 in F1 score when only segments with a bird call were considered"; calls per 5 s segment SNE 1.19, COL 0.66, COR 0.5, SSW 0.52; COR worst, its ground truth had 6 species with <25 training samples making up 15% of annotations; COL was "+0.144 in F1 score" above COR despite having no soundscape training data. Figures 3 to 5 (top-50 run scores, per-species histograms, per-location bars) are images; no further numbers extractable from the text.
- What top teams shared (quoted): "deep convolutional neural networks were the go-to tool"; "off-the-shelve architectures pre-trained on ImageNet (like EfficientNet [9], DenseNet [10], or ResNet [11])"; "The vast majority of systems used mel scale spectrograms as input data, applied mixup [12] and specaugment [13] to diversify the training data"; metadata "used to estimate the occurrence probability of individual bird species to post-filter predictions in many submissions". Lessons: "Post-processing of detections and the use of additional metadata were key to achieve top results. However, the overall impact of metadata (e.g., location and time) was only incremental and significantly lower than expected"; "threshold tuning (especially for 'nocall' segments) had a significant impact, often masking the real performance of the algorithms"; "many participants relied on separate 'nocall' detection systems".

#### Team papers
- paper-136: "Birdcall Identification Using CNN and Gradient Boosting Decision Trees with Weak and Noisy Supervision", Naoki Murakami, Hajime Tanaka, Masataka Nishimori, https://ceur-ws.org/Vol-2936/paper-136.pdf. Maps to: 1st, Dr.北村の愉快な仲間たち (abstract: "a winning solution"; overview lists the team by name; private 0.6932).
  - ResNeXt50 nocall detector on freefield1010 used only at training time to weight labels and build stage-3 targets.
  - 10 ResNeSt50 multilabel models on 7 s 128x281 precomputed mels, mixup, secondary labels at 0.6 x detector output; averaged F1 0.788 on train_soundscapes.
  - LightGBM over top-5 candidates with metadata and neighbour-frame features; ternary-search threshold; nocall injection (CV 0.833286 to 0.837063). Reports public 0.7620 vs 0.7736 in overview (discrepancy).
- paper-134: "Recognizing bird species in diverse soundscapes under weak supervision", Christof Henkel, Pascal Pfeiffer, Philipp Singer, https://ceur-ws.org/Vol-2936/paper-134.pdf. Maps to: 2nd, new baseline (abstract: "achieving second place"; Kaggle members christofhenkel, ilu000, philippsinger).
  - 30 s crops split into six 5 s parts through a timm CNN, GeM pooling, one linear layer over 397 classes; rating-weighted BCE, one-sided label smoothing 0.01 to 0.025.
  - 2D mixup within and between recordings plus bird-free noise (freefield1010, BirdVox-DCASE-20k, BirdCLEF2020 validation).
  - Percentile thresholding (0.9987 CV, 0.9981 test), binary-model adjustment with 15 binary models, 9 models x 6 seeds; ensemble CV 0.8000 / public 0.7998 / private 0.6893.
- paper-131: "Weakly-Supervised Classification and Detection of Bird Sounds in the Wild. A BirdCLEF 2021 Solution", Marcos V. Conde, Kumar Shubham, Prateek Agnihotri, Nitin D. Movva, Szilard Bessenyei, https://ceur-ws.org/Vol-2936/paper-131.pdf. Maps to: 10th, Ed and Satoru (paper: "10th place of 816 teams"; overview names the team; LB members include prateekagnihotri, nitindatta, bessenyeiszilrd).
  - ResNeSt-50 best backbone (OOF F1 0.755, train-soundscape F1 0.706) trained on 7 s librosa mels with 6 augmentation types and label smoothing.
  - Ensemble of 13 models including Cornell 2020 1st and 2nd place models.
  - Post-processing with rolling means (RM3, RM9) and clip-level features to remove false positives, separate nocall and call thresholds, nocall-weighted CV.
- paper-137: "STFT Transformers for Bird Song Recognition", Jean-Francois Puget, https://ceur-ws.org/Vol-2936/paper-137.pdf. Maps to: 11th, CPMP (abstract: "led to a 11th rank"; overview "Team CPMP").
  - ViT/DeiT fed with spectrogram time slices as patches (256x576 spectrogram, 576 time steps of 16x16 reshaped to a 24x24 grid), reusing ImageNet weights.
  - Alone "would have got the 15th rank"; blended with two EfficientNet-B3 CNNs for the final submission.
  - Claim: works because it "does not learn pitch invariant patterns".
- paper-139: "Learning to Monitor Birdcalls From Weakly-Labeled Focused Recordings", Jan Schlüter, https://ceur-ws.org/Vol-2936/paper-139.pdf. Maps to: 12th, Jan Schlüter (abstract: "the twelth best entry"; F-score 0.672).
  - Ensemble of CNNs incl. AudioSet-pretrained Cnn14, trained on 30 s excerpts with log-mean-exp global pooling.
  - Noise augmentation from bird-free recordings; magnitude warping and high-frequency damping.
  - Two-timescale inference: 30 s windows (50% overlap) set the allowed species, 5 s windows with a low threshold.
- paper-141: "BirdCLEF 2021: building a birdcall segmentation model based on weak labels", Maxim V. Shugaev, Naoya Tanahashi, Philip Dhingra, Urvish Patel, https://ceur-ws.org/Vol-2936/paper-141.pdf. Maps to: 18th, Just do it (abstract: 0.6605 private, "top-18"; overview "Team Just do it"; writeup thanks @urvishp80, @philipkd, @naoism).
  - Segmentation model with global multi-head self-attention and log-sum-exp aggregation, multistep training with segmentation pseudo labels and smart sampling.
  - Hand-labelled nocall and human-voice ranges in short audio (released as a dataset).
  - External noise (Rainforest) against domain mismatch; single model 0.7598 / 0.6486; 2.5 s shifted-chunk averaging.
- paper-132: "Bird-Species Audio Identification, Ensembling 1D + 2D Signals", Gyanendra Das, Saksham Aggarwal, https://ceur-ws.org/Vol-2936/paper-132.pdf. Maps to: Team Error_404 (overview), paper says "67th position"; rank not in the API top 15, UNVERIFIED.
  - Binary bird-present classifier plus multiclass classifier, on both spectrograms (2D) and raw waveform (1D, ReSE-Multi with self-attention).
  - ATDemucs: Demucs with self-attention replacing BiLSTM for source separation before classification (experimental).
  - Voting, scaling and direct averaging ensembles; 0.6179 private.
- paper-138: "TUC Media Computing at BirdCLEF 2021: Noise augmentation strategies in bird sound classification in combination with DenseNets and ResNets", Arunodhayan Sampathkumar, Danny Kowerko, https://ceur-ws.org/Vol-2936/paper-138.pdf. Maps to: Team Arunodhayan (overview); Kaggle rank UNVERIFIED.
  - Noise augmentation with background noise cut from soundscape parts without bird activity, plus spectrogram augmentation.
  - 6 location-based sub-datasets (test sites, US, Costa Rica, Colombia species) to diversify models; DenseNet and ResNet backbones.
  - Framewise post-processing; paper reports a 12-model ensemble at public 0.6487 / private 0.6034, while the overview reports a 9-model ensemble at 0.5890 / 0.6799 (discrepancy, UNVERIFIED).


## G2Net Gravitational Wave Detection (`g2net-gravitational-wave-detection`)

### Facts
- Opened 2021-06-30, final submission deadline 2021-09-29 23:59 UTC; entry and team-merger deadline September 22, 2021 (API, Timeline page).
- Teams: 1219 (API totalTeams).
- Prize: USD 15,000 total: 1st $6,000, 2nd $5,000, 3rd $4,000 (Prizes page).
- Metric: "area under the ROC curve between the predicted probability and the observed target". For each `id` in the test set, predict "a probability for the `target` variable"; file has header `id,target` (Evaluation page; API name "Area Under Receiver Operating Characteristic Curve").
- Data: "simulated gravitational wave measurements from a network of 3 gravitational wave interferometers (LIGO Hanford, LIGO Livingston, and Virgo)". Each `npy` sample holds 3 time series (one per detector), each spans 2 sec, "sampled at 2,048 Hz" (so 3 x 4096). Each series is noise or noise plus a simulated binary black hole signal (`target=1`); 15 waveform parameters (masses, sky location, distance, spins, orientation, polarisation, arrival time, phase) were "randomised according to astrophysically motivated prior distributions" and are not provided. The page notes a typical detectability threshold of integrated SNR above ~8 and that "in nearly all cases ... these signals are not visible by eye in the time series". Train/test sizes are not stated on the data page (Data page).
- Labels: one binary target per sample in `training_labels.csv`; no noisy-label or partial-label scheme is described by the host (Data page).
- Submission: CSV submission (no Code Requirements page). Daily submissions cap 5 (API).
- External data: no rule text in the fetched pages.
- Community note: forum topic 275316 is titled "Why sharing top 3x solution in the last hour of the competition?!?!?" (title only; the 73rd-place writeup also asks which notebook that topic refers to).

### Final private leaderboard, top 10
| Rank | Team | Private | Public rank | Writeup |
|---|---|---|---|---|
| 1 | KDL (denisbsu, selimsef) | 0.88538 | 1 | yes, two parts: Deep Learning (275476) + DSP (275507) |
| 2 | [Aillis.jp] EventHorizon (analokamus) | 0.88299 | 2 | yes (275341) |
| 3 | GOGOGO [JarvisLabs.ai] (anjum48, iafoss, yamsam, richx86, vincentwang25) | 0.88291 | 4 | yes (275617) |
| 4 | OGOGOG [JarvisLabs.ai] | 0.88272 | 3 | yes (275331) |
| 5 | Gleb (bakeryproducts) | 0.88233 | 8 | yes (275334) |
| 6 | [YUAN.AI] outrunner | 0.88230 | 5 | yes (275343) |
| 7 | Yan Zhang (annealer) | 0.88165 | 6 | yes (275349) |
| 8 | [NVIDIA] KAGRA (titericz, cpmpml, onodera) | 0.88150 | 11 | yes (275335 augmentation part + cpmpml 275433) |
| 9 | Young for you | 0.88149 | 9 | no writeup found |
| 10 | Alex&Myles&Coolz&Jonny | 0.88148 | 10 | yes (275353) |

Very little shake-up: the top 2 held public ranks 1 and 2, and the whole private top 10 came from the public top 11; the biggest climbs were 8th (11th on public) and 5th (8th on public), while public 7th (Hoyeol Sohn) slid to 11th. The margins are tiny (ranks 7 to 11 span 0.88165 to 0.88148), except 1st place, which is 0.0024 clear of 2nd.

### Writeups found
24 writeups found (19 LB-linked plus 5 extra forum topics).

| Rank | Team | URL | Key idea (one line) |
|---|---|---|---|
| 1 | KDL (Deep Learning part) | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/kdl-top-1-solution-deep-learning-part | Raw-strain 1D CNN (Inception-like multi-kernel blocks), separate per-detector encoders feeding a ResNet34, pretrained 200 epochs on self-generated synthetic data then fine-tuned 1 epoch |
| 1 | KDL (DSP part, denisbsu) | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275507 | Realised all noise was generated; regenerated noise from data PSD and BBH signals with PyCBC SEOBNRv4_opt, tuned parameter distributions iteratively via auxiliary regression |
| 2 | [Aillis.jp] EventHorizon | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/aillis-jp-eventhorizon-2nd-place-solution-trainabl | Trainable frontends (CWT, WaveNet, CNN) into 2D CNNs plus 1D nets, soft pseudo-labels, Ridge stacking of 20 greedily selected models |
| 3 | GOGOGO [JarvisLabs.ai] | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/gogogo-jarvislabs-ai-3rd-place-solution | Whitening with average negative-sample PSD on extended waves; per-detector-branch 1D CNN (V2) plus CQT/CWT 2D models; GW simulation pretraining; CMA-ES ensemble |
| 4 | OGOGOG [JarvisLabs.ai] | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/ogogog-jarvislabs-ai-4th-place-solution-brief-summ | Deep residual 1D CNN on horizontally stacked bandpassed waves with LSTM head (single model gold zone) plus CQT/CWT 2D models |
| 5 | Gleb | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/gleb-5th-place-solution-instead-of | Mean-PSD whitening, 5x 2D CNN CQT ensemble; argues RegNet/ResNet beat EfficientNet and are 4x faster |
| 6 | [YUAN.AI] outrunner | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/yuan-ai-outrunner-6th-place-solution | DCT, trainable bandpass filter, IDCT, then 1D CNN to a 512x256x3 map into ResNet34 |
| 7 | Yan Zhang | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/yan-zhang-7th-place-solution | Shared per-detector WaveNet frontend (TF on TPU) feeding EfficientNet-B3, WaveNet+GRU, WaveNet heads |
| 8 | [NVIDIA] KAGRA (augmentation part, onodera) | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/nvidia-kagra-8th-place-solution-augmentation-part | "zebra mixup" (interleave samples of two waves), negative flip, swap channels between negatives, LIGO swap |
| 8 | [NVIDIA] KAGRA (cpmpml part) | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275433 | CQT images divided by mean negative image (better than whitening), EfficientNetV2; admits they missed 1D models |
| 10 | Alex&Myles&Coolz&Jonny | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/alex-myles-coolz-jonny-10th-place-solution-cwt-1d- | Train CWT + 2D CNN, then replace CWT with a same-size multi-layer 1D conv and keep training |
| 11 | Hoyeol Sohn | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/hoyeol-sohn-11th-place-brief-solution | Two ~24-layer residual dilated 1D CNNs with two bandpass settings, averaged; large ensembling gain |
| 12 | SiN Nakaism924 | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/sin-nakaism924-12th-place-solution-sin-nakaism924 | Reused SETI code: CQT (random window as TTA) + CWT stacked, EfficientNet-B4; stacking 137 models |
| 13 | solvers club, 4Curry&1Lasagna | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/solvers-club-4curry-1lasagna-13th-place-solution | Mean-PSD normalisation, parallel/double CWT 2D CNNs; MLP stacking of ~50 models lifted public 0.8823 to 0.8830 |
| 15 | Fumihiro Kaneko | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/fumihiro-kaneko-15th-place-solution | Average-PSD whitening, CQT abs + angle, simple EfficientNet, time-shift crop (+0.002), fixed GeM p=3 |
| 18 | hengck23 | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275318 | Learnable CQT kernels plugged into ResNet34 (freeze first epoch); private/public 0.8806/0.8822 |
| 19 | We did it? | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/we-did-it-19th-place-solution | CQT with extra channels H+L and H-L; mixing waves as augmentation |
| 21 | Neutron Net | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/neutron-net-notes-on-g2-comp | 96 full-fold models; long list of tried ideas incl. real LIGO data pretraining and pycbc injection |
| 23 | AfterParty | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/afterparty-23rd-place-solution | 6 2D CNN + 3 1D CNN blend; Hard MixUp with max target; stride (1,2) stem |
| 54 | Yuki & schulta & Chizuchizu | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/yuki-schulta-chizuchizu-public-69th-private-54th-s | EfficientNet-B7 CQT with Triplet Attention, Swin, CWT, 1D CNN from public kernel |
| 72 | Omastar | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/omastar-lb61th-pb72th-solution-please-tell-me-your | 21-model CWT EfficientNet ensemble weighted by OOF ridge |
| 73 | brachester | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/brachester-a-technique-that-worked-for-me-0-001-0- | Batches built with 30% "low SNR" samples, SNR proxied by model error |
| not stated | meaninglesslives (self-supervised) | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275390 | Barlow Twins treating the 3 detectors as augmented views of one signal; 0.851 LB |
| not stated | yassinealouini (lessons) | https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/276146 | Lessons: fast baseline (TFRecord + TPU), should have split time with 1D models |

### Decision log, 1st place (KDL)
Sources: Deep Learning part (275476) and DSP part (275507).

| Step | Kind | What | Quote from writeup (verbatim, short) | CV / LB numbers |
|---|---|---|---|---|
| 1 | Observation | Front-end comparison: CQT and nnAudio spectrograms lost to raw signal | "CQT - could not make it past 0.87" | CQT under 0.87 |
| 2 | Observation | Filtering needed before any learning; filtfilt 5th-order high-pass at 20.43 Hz (DSP part) | "the NN could not even start learning without filtering" | not stated |
| 3 | Decision | Skip whitening: 2 s pieces too short, whitening is an arbitrary frequency-domain filter (DSP part) | "we decided just to skip it" | not stated |
| 4 | Experiment | Optimizer swap on simple conv-bn-silu 1D CNN (kernels 64, 32, 16, 8) | "Switching to SGD with weight decay and nesterov momentum improved LB score to" | 0.877 (5-fold, AdamW era) to 0.880 public |
| 5 | Experiment | Inception-like block with 5 kernel sizes | "Inception like block with 5 different kernels (16, 32, 64, 128, 256) allowed us to get 0.8823 single model LB score." | 0.8823 single; small ensemble 0.883 public |
| 6 | Observation | PSD too smooth for real data, so all data synthetic; generate own noise from data PSD (DSP part) | "We realized that everything in the data was generated." | not stated |
| 7 | Hypothesis / Experiment | Reproduce signal generation with PyCBC/LALSuite; tune chirp mass and distance distributions iteratively via auxiliary regression targets (DSP part) | "We used SEOBNRv4_opt approximant for speed and functionality" | not stated |
| 8 | Evidence | Synthetic data: mixing with train fails, augmentations harmful, pretrain then fine-tune wins | "pretraining on synthetic data and fine tuning on the train set works great" | 0.8836 public single Conv1d |
| 9 | Decision | Separate conv1d encoder per detector (Virgo noise differs) | "it makes sense to use a separate conv1d encoder for each channel" | 0.8842 public |
| 10 | Decision | ResNet34 fuses per-channel 1D features; auxiliary SNR, chirp mass, Q regression; 200 epochs pretrain, 1 epoch fine-tune | "That’s where resnet34 came into play and surprisingly it worked better than other 2D models." | 0.8858 public; final private 0.88538 |

Pipeline summary (KDL): Raw strain (3 x 4096 at 2048 Hz), high-pass Butterworth (filtfilt, 5th order, 20.43 Hz) plus an additional notch filter for a 300 Hz noise injection on both LIGO channels (DSP part); no whitening. Model: separate 1D CNN encoders per detector built from Inception-like `ConcatBlockConv5` blocks (kernel sizes k, 2k, k/2, k/4, 4k), whose concatenated outputs form a 2D map fed to ResNet34 (DL part). Loss: binary classification plus auxiliary regression of SNR, chirp mass and Q during pretraining (loss function name not stated). Synthetic data: 2 million noise samples and 1 million pure signal samples, positive = random noise + random signal; signals generated with PyCBC SEOBNRv4_opt at a higher rate then downsampled, chirp mass range estimated 5 to 50, distance initially (500, 3000), events "(Almost) All" in the second half. Augmentation: early models used channel shuffle (Hanford/Livingston), 5 ms shifts, freq/time masking; final best models used none ("the best models are without any augmentations and trained with AdamW optimizer"). Label handling: no label cleaning; they report a "reverse labels mystery": training on hard OOF subsets made reversed predictions score better, attributed to the SNR wall ("some positive samples can be considered as just noise"), seen on synthetic data too. Pseudo-labelling: not stated. Inference / post-processing: not stated. Ensemble size: not stated (2nd place describes 1st as winning "with a single ResNet34 model" UNVERIFIED as KDL's own claim). Compute: early 1D model trained in "less than 1 hour" on a single GPU; otherwise not stated. Did not work: denoising autoencoder (weak on low-amplitude signals), OHEM (collapse), binary segmentation (no LB gain), whitening never used. Code: https://github.com/denisbsu/g2net-generation.

### Decision log, 2nd place ([Aillis.jp] EventHorizon)
| Step | Kind | What | Quote from writeup (verbatim, short) | CV / LB numbers |
|---|---|---|---|---|
| 1 | Hypothesis | Architecture (frontend) is the main lever | "Neural network architecture played the most important role for improving the performance." | not stated |
| 2 | Observation | Learnable frontends beat fixed CWT/CQT | "Trainable frontend in general outperformed fixed frontend." | not stated |
| 3 | Experiment | Bandpass per network family; whitening tried | "Whitening did not work." | not stated |
| 4 | Experiment | Augmentations on wave and spectrogram; only Gaussian noise (2D nets) and amplitude flip (1D nets) kept | "only a few of wave augmentations worked" | not stated |
| 5 | Experiment | Retrain on soft pseudo-labelled test set, with label smoothing | "Re-training on soft(continuous) pseudo-labelled test dataset improved AUC by ~0.001." | ~+0.001 AUC |
| 6 | Evidence | Stacking keeps improving with more models | "A constant improvement in both CV and LB was observed as I add more model into the stacking model." | 5 models CV 0.88242 / public 0.8839 / private 0.8825 |
| 7 | Decision | Cross-validated Ridge stacking with greedy selection of 20 models | "Finally, I run greedy model selection and chose 20(/10/5) models to maximize CV." | 20 models CV 0.88283 / public 0.8845 / private 0.8829 |

Pipeline summary (EventHorizon): Bandpass [16, 512] Hz for CWT-CNN and trainable-frontend CNN, [30, 300] Hz for 1D CNN; no whitening. Frontends (from the repo README experiment table, the writeup shows them only as images): CWT, WaveNet and CNN frontends into 2D backends (EfficientNet-B2/B3/B4/B6/B7, EfficientNetV2-M/L, DenseNet201, XCiT-tiny, ResNet200D) at input sizes 128x1024 to 384x768, plus 1D models (ResNet1d-18, WaveNet, DenseNet1d-121). Best single in the README: WaveNet frontend + EfficientNetV2-M, CV 0.87861 / public 0.8831 / private 0.8815. Training: 8 epochs, Adam, CosineAnnealingWarmRestarts(8), BCE, target-stratified 5-fold CV. Augmentation: Gaussian noise for 2D, flipped wave amplitude for 1D (README TTA option "FlipWave"). Label handling: not stated beyond label smoothing during pseudo-labelling. Pseudo-labelling: soft (continuous) labels on test, ~+0.001 AUC; all 20 final models in the README are "Pseudo" experiments. Ensemble: cross-validated Ridge regression over OOFs, greedy selection of 20 models. Compute: not stated in the writeup. Code: https://github.com/analokmaus/kaggle-g2net-public.

### Decision log, 3rd place (GOGOGO [JarvisLabs.ai])
| Step | Kind | What | Quote from writeup (verbatim, short) | CV / LB numbers |
|---|---|---|---|---|
| 1 | Observation | pycbc whitening corrupts 2 s boundaries; averaging PSD over all negatives fixes it, plus derivative-continuous wave extension and Tukey window | "We reduce the variance of estimated PSD by taking the average PSD for all negative training samples. This is the key to make whitening work" | not stated |
| 2 | Hypothesis | Detection is cross-detector correlation with ~10-20 ms shifts, so early concatenation is wrong | "GW is not just a signal of the specific shape, but rather a correlation in signal between multiple detectors" | V0 early concat CV 0.8768 |
| 3 | Experiment | Per-detector branches (LIGO weights shared), late concat (V1), then second concat (V2) | "So we extend our individual branches and perform the second concatenation at the next convolutional block (V2 architecture)." | V1 CV 0.8789, V2 CV 0.8804 |
| 4 | Experiment | Curriculum-style GW simulation pretraining with low-SNR injection | "inject the signal into the noise with a given SNR following max(random.gauss(3.6,1),1) distribution" | +2 to 8 bps |
| 5 | Experiment | Rank-loss fine-tune, sign-flip and LIGO-swap TTA, MC dropout | "64 fold MC dropout gave an additional" | rank loss ~1 bps, TTA ~2 bps, MC dropout ~1 bps; best 1D single CV 0.8819 / public 0.8827 / private 0.8820 |
| 6 | Evidence | Adversarial validation between train and test | "gave 0.5 AUC = train and test data are indistinguishable" | AUC 0.5 |
| 7 | Decision | CMA-ES on logits with PolynomialFeatures as final ensemble (15 1D + 8 2D) | "It brings the highest CV and LB but with a little chance of overfitting." | best submission 0.8829 |
| 8 | Decision | Second submission simulates private LB by holding out 16% of OOF from weight optimization | "Our second submission is based on a simulation of the private LB by excluding 16% of our OOF data out of CV optimization." | held-out estimate matched private 0.8828 for one submission |

Pipeline summary (GOGOGO): Whitening with average FFT/PSD of all negative training samples, wave extended to (3, 8192) keeping the first derivative continuous, Tukey window alpha 0.5; optional 0.05 spectral dropout. 1D model: per-detector extractor + Res blocks (LIGO1/LIGO2 weights shared), double concatenation (V2), SiLU, GeM instead of strided conv, concat pooling, CBAM and stochastic depth, width n = 16 or 32; best single 0.8819/0.8827/0.8820 (CV/public/private), "~8 hours of training". 2D model: CQT/CWT of the whitened signal, `CQT1992v2(sr=2048, fmin=20, fmax=1000, window='flattop', bins_per_octave=48, filter_scale=0.25, hop_length=8)`, resized 128x128 to 512x512, a 4th linear-gradient frequency-encoding channel; EfficientNet B3/B4/B5/B7, EfficientNetV2-M, ResNet200D, Inception-V3; best single 0.87875/0.8805/0.8787. A joint 1D+2D model scored 0.8815/0.8831/0.8817. Loss: BCE, then rank loss for 2 epochs at low LR; optimizers AdamW and RangerLars+Lookahead. Augmentation: 1D mixup before CQT/CWT, LIGO channel swap (train and TTA); 1D TTA: vflip (x -1), LIGO swap, Gaussian noise, time shift, time mask, MC dropout. Label handling: not stated (hard-positive upweighting tried, not made to work). Pseudo-labelling: soft, "leak-free" pseudo labels from ensemble, 4 to 6 epochs. Synthetic data: GW simulation varying total mass and mass ratio, SNR max(N(3.6,1),1), pretraining 2 to 4 epochs. Ensemble: 15 1D + 8 2D models, CMA-ES on logits (beat CMA-ES on rank > scipy > NN). Compute: JarvisLabs.ai GPU workstations; GPU type not stated.

### Per-writeup technique blocks (ranks 1-10)

#### 1. KDL, Deep Learning part (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/kdl-top-1-solution-deep-learning-part)
- Front end: raw signal (beat CQT, which "could not make it past 0.87", and nnAudio spectrograms); "3 channels of raw signal filtered with butterworth filter at 20hz" (highpass at 20Hz); no whitening.
- Model / backbone: baseline conv-bn-silu blocks + maxpools, kernels 64 -> 32 -> 16 -> 8; then Inception-like `ConcatBlockConv5` (kernels k, k*2, k//2, k//4, k*4 plus identity, 1x1 fuse), start block 32/64/128, later 5 kernels (16, 32, 64, 128, 256); final: separate conv1d encoder per detector whose output feeds ResNet34 (2D). Pretrained weights for ResNet34: not stated.
- Head / pooling: split encoders + linear classifier on concatenated features (0.8842), replaced by ResNet34 fusion; pooling not stated.
- Label handling: not stated as a technique; "OHEM collapse and reverse labels mystery": hard-example subsets scored better with reversed predictions (1 - p), attributed to the SNR wall.
- Loss: not stated by name; auxiliary prediction of signal parameters "(SNR, chirp mass, Q)" during pretraining.
- Augmentations: early: channel shuffle (only Hanford, Livingston), minor time shifts between channels, 5ms; improved Conv1D: freq masking, time masking, small shifts, channel shuffle; final: none ("Augmentations during finetuning or pretraining negatively affected CV").
- Training schedule: Conv1D: SGD, wd=1e-4, nesterov momentum, lr 0.1 cosine annealing, batch size 128, 40 epochs, 5 folds; synthetic pretraining around 100 epochs then 5-fold fine-tune; best: pretraining 200 epochs, fine-tune 5 folds "just 1 epoch", AdamW; pretraining epoch size = train-set size.
- Pseudo-labelling / self-training: not stated; synthetic pretraining on 2 million noise + 1 million pure signal samples (positive = random noise + random signal).
- Inference: not stated (no TTA described); "A small ensemble" at the Conv1D stage.
- Reported effects: baseline single 5-fold Conv1D: 0.877 public LB; SGD instead of AdamW: -> 0.880; Inception 3 kernels: 0.88 -> 0.881; 5 kernels: 0.8823 single; small ensemble: 0.883; synthetic pretrain + fine-tune: 0.8836 public single Conv1d; split encoders + linear: 0.8842; ResNet34 + aux params + 200-epoch pretrain: 0.8858 public.
- What did not work: AdamW / MadGrad for Conv1D without synthetic data; adding more kernel sizes; mixing synthetic data with train; augmentations with synthetic data; binary segmentation ("did not get any boost on the LB"); denoising autoencoder (poor on medium to low amplitude); OHEM (model collapsed).
- Compute: single GPU, early training "less than 1 hour"; overfit after ~20 epochs, "around 30 mins".

#### 1. KDL, DSP part, denisbsu (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275507)
- Front end: "double application (filtfilt) of 5th order high-pass filter with critical frequency at 20.43Hz"; order down to 2 and cutoff down to 15Hz also workable, no LB benefit; additional notch filter for the 300Hz noise injection on channels 0 and 1; whitening skipped (2 s pieces too short; whitening "is equivalent to applying an arbitrary frequency-domain filter"); PSD via modified Welch method with Hanning window.
- Model / backbone: not stated here (see DL part).
- Head / pooling: not stated.
- Label handling: "quite a lot of our samples are indistinguishable from noise (if noise present) by SNR"; same "inversion of labels" on generated data.
- Loss: classification plus regression targets for generated-signal parameters (chirp mass, distance, then SNR); loss names not stated.
- Augmentations: channels 0 and 1 swap (100% matched PSD) "for a while".
- Training schedule: not stated.
- Pseudo-labelling / self-training: not stated. Synthetic data: noise generated from data PSD; signals with PyCBC/LALSuite `SEOBNRv4_opt` generated at higher frequency then downsampled; only BH-BH mergers, chirp mass 5 to 50, events "(Almost) All" in the second half, distance first estimated (500, 3000); iterative loop: pick parameter, train NN with regression on it, adjust its distribution, regenerate.
- Inference: not stated.
- Reported effects: eyeballed parameter distributions: "not really beneficial"; generated noise alone: "it helped"; SNR as regression target: "helped a little". No numbers given.
- What did not work: whitening (skipped); public reverse-engineering notebook too slow for volume; eyeballed parameter ranges.
- Compute: not stated. Code: https://github.com/denisbsu/g2net-generation

#### 2. [Aillis.jp] EventHorizon (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/aillis-jp-eventhorizon-2nd-place-solution-trainabl)
- Front end: bandpass [16, 512] for CWT-CNN and trainable-frontend CNN, [30, 300] for 1d-CNN; trainable frontends (CWT, WaveNet, CNN per repo README); whitening did not work.
- Model / backbone: 2D: efficientnet-b2/b3/b4/b6/b7, effnetv2-m/l, densenet201, xcit-tiny-p16, resnet200d; 1D: ResNet1d-18, WaveNet, DenseNet1d-121 (README table). Pretrained weights: not stated.
- Head / pooling: not stated.
- Label handling: label smoothing during pseudo-label training.
- Loss: BCE.
- Augmentations: gaussian noise for 2d-CNN networks; flipped wave amplitude for 1d-CNN.
- Training schedule: 8 epochs, Adam, CosineAnnealingWarmRestarts(8), target stratified 5 fold CV.
- Pseudo-labelling: re-training on soft (continuous) pseudo-labelled test data.
- Inference: TTA option FlipWave (README); cross-validated Ridge stacking, greedy selection of 20 (/10/5) models.
- Reported effects: soft pseudo-labels: "improved AUC by ~0.001"; stacking 5 models: CV 0.88242 / Public LB 0.8839 / Private LB 0.8825; 10 models: CV 0.88270 / 0.8842 / 0.8827; 20 models: CV 0.88283 / 0.8845 / 0.8829; best README single (Pseudo21, WaveNet + effnetv2-m): CV 0.87861, public 0.8831, private 0.8815.
- What did not work: whitening; fixed frontends (underperformed trainable); most wave and spectrogram augmentations.
- Compute: not stated.

#### 3. GOGOGO [JarvisLabs.ai] (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/gogogo-jarvislabs-ai-3rd-place-solution)
- Front end: extend signal to (3,8192) keeping first derivative continuous; Tukey window alpha 0.5; whitening with PSD from average FFT of all negative training examples; 0.05 spectral dropout in some runs. 2D: `CQT1992v2(sr=2048, fmin=20, fmax=1000, window='flattop', bins_per_octave=48, filter_scale=0.25, hop_length=8)` on whitened data, plus CWT; resize 128x128 to 512x512; 4th channel = linear gradient (-1, 1) along frequency.
- Model / backbone: 1D: per-detector branches (extractor + Res blocks, LIGO1/LIGO2 shared weights), V2 double concatenation, SiLU, GeM instead of strided conv, CBAM, Stochastic Depth, width n = 16 and 32, one ResNeSt variant; 2D: EfficientNet B3/B4/B5/B7, EfficientNetV2-M, ResNet200D, Inception-V3, ResNeXt (early). Pretrained weights: not stated.
- Head / pooling: concatenation pooling at end of conv part (1D).
- Label handling: soft labels; hard-positive weighting tried, not made to work.
- Loss: BCE, Rank Loss.
- Augmentations: 1D mixup prior to CQT/CWT; LIGO channel swap (train and TTA); MixUp.
- Training schedule: 1D: pretrain on simulated GW 2~4 epochs, pseudo-label training 4~6 epochs, rank loss with low lr 2 epoch; optimizers AdamW, RangerLars+Lookahead.
- Pseudo-labelling: "Soft leak-free pseudo labeling from ensemble results". Simulation: total mass and mass ratio distributions, SNR max(random.gauss(3.6,1),1).
- Inference: 1D TTA vflip (x -1), LIGO channel swap, Gaussian noise, time shift, time mask, 64 fold MC dropout; 2D TTA LIGO shuffle; ensemble 15 1D + 8 2D via CMA-ES on logits with PolynomialFeatures; second sub: weights optimised excluding 16% of OOF.
- Reported effects: V0 0.8768 -> V1 0.8789 -> V2 0.8804 (CV); simulated GW pretraining 2-8bps; rank loss ~1bps; TTA (x -1, channel swap) ~2bps; MC dropout ~1bps; best 1D 0.8819/0.8827/0.8820; best 2D 0.87875/0.8805/0.8787; joint 1D+2D 0.8815/0.8831/0.8817; ensemble methods: CMA-ES logit > CMA-ES rank > Scipy > NN; best sub 0.8829; held-out estimate 0.8828.
- What did not work: deeper nets, smaller/larger extractor conv size, MHSA / Bottleneck Transformers, dense or ResNeXt blocks, learnable CWT-like extractors (FFT -> weights -> iFFT), WaveNet-like nets, pretrained ViT after extractors, most 2D augmentations (mixup, cutout); pycbc whitening directly.
- Compute: JarvisLabs.ai GPU workstations; best 1D "~8 hours of training".

#### 4. OGOGOG [JarvisLabs.ai] (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/ogogog-jarvislabs-ai-4th-place-solution-brief-summ)
- Front end: 1D: horizontal stacking of the three waves to (1,4096*3), band pass filtering (cutoffs not stated). 2D: signal tukey -> band pass -> normalized by norm_by =[7.729773e-21,8.228142e-21, 8.750003e-21] -> nnAudio CQT1992v2 / CQT2010 with sr 2048, fmin 30, fmax 400, hop_length 4, bins_per_octave 12, filter_scale 0.3; CWT models too. Earlier tried bandpass, whitening, denoising AEs, CWT.
- Model / backbone: deep conv1d with residuals (resnet-like); 2D backbones not stated.
- Head / pooling: LSTM head (beat linear, GRU, transformer, BERT-like heads).
- Label handling: not stated.
- Loss: not stated.
- Augmentations: 2D: coloredNoise (channel-wise) and shift (sample-wise) via torch audiomentations; 1D not stated.
- Training schedule: not stated.
- Pseudo-labelling: not stated.
- Inference: ensemble of 1D and CQT/CWT 2D models; weights not stated.
- Reported effects: simple 8-layer conv1d + 2x linear head: cv 0.8766 Lb 0.8788; final single custom 1D: 0.8838 public LB / 0.8823 private LB; 2D/CQT work reached "top 15x".
- What did not work: LSTM, GRU, transformer sequence models vs plain conv1d.
- Compute: JarvisLabs.ai GPU instances; hours not stated.

#### 5. Gleb (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/gleb-5th-place-solution-instead-of)
- Front end: PSD whitening with precomputed mean PSD for each channel; custom window function: mirrored sigmoid; 2d CQT fmin=16, fmax=1024, hop=12.
- Model / backbone: 2D CNNs: RegNet, ResNet, EfficientNets; transformers tried.
- Head / pooling: not stated.
- Label handling: not stated.
- Loss: not stated.
- Augmentations: 1d augs: shift, noise, mixup, cutmix, shuffle.
- Training schedule: not stated.
- Pseudo-labelling: not stated.
- Inference: 5xCNN 2d ensemble with TTA, models and EMA's.
- Reported effects: best EN ensemble 8830 LB; RegNet/ResNet beat EN "on the first try" and are "4x times faster"; transformers "barely able to go into 88.+ on LB".
- What did not work: EfficientNets (relative to RegNet/ResNet).
- Compute: not stated.

#### 6. [YUAN.AI] outrunner (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/yuan-ai-outrunner-6th-place-solution)
- Front end: wave -> dct -> trainable bp filter -> idct -> 1dcnn/cwt.
- Model / backbone: 1dcnn/2dcnn/resnet/effnetv2/lstm; best single 4096x3 -> 1dcnn -> 512x256x3 -> resnet34.
- Head / pooling: not stated.
- Label handling: not stated.
- Loss: not stated.
- Augmentations: random shift wave separately, up to 1/32 second; random change phase.
- Training schedule: fine tune on cropped wave (ex. [1536:-256]) for more model blending; rest not stated.
- Pseudo-labelling: not stated.
- Inference: TTA (type not stated); blending.
- Reported effects: best single private LB 0.8810 (single fold with TTA).
- What did not work: not stated.
- Compute: not stated.

#### 7. Yan Zhang (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/yan-zhang-7th-place-solution)
- Front end: 30Hz highpass filtering; normalized by the absolute means of individual observations; learned frontend: two WaveNet stacks (dim=128, dilations=12, kernel_size=5) with dense layers, 3 observations folded into batch, then BN + gelu.
- Model / backbone: Model1 Efficient B3 (size=128*128); Model2 Wavenet + GRU; Model3 Wavenet. Pretrained weights: not stated.
- Head / pooling: not stated.
- Label handling: not stated.
- Loss: not stated.
- Augmentations: Roll +/-500 points (p=0.5); Scale 0.85-1.15 (p=0.5); Multiply -1 (p=0.5).
- Training schedule: not stated.
- Pseudo-labelling: not stated.
- Inference: not stated.
- Reported effects: Model1 CV 87.79-88.04; Model2 CV 87.80-88.05; Model3 CV 87.83-88.07.
- What did not work: not stated.
- Compute: TF trained on TPU.

#### 8. [NVIDIA] KAGRA, augmentation part (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/nvidia-kagra-8th-place-solution-augmentation-part)
- Front end: not stated in this part.
- Model / backbone: not stated in this part.
- Head / pooling: not stated.
- Label handling: negative-only augmentations keep labels valid (flip and swap applied only to negatives).
- Loss: not stated.
- Augmentations: Zebra Mixup (`wave_new[:, 0:4096:2] = wave1[:, 0:4096:2]`, odd samples from wave2); Negative Flip (time reverse, "Worked for only negative sample"); Swap with Other Negative (each channel p=0.5); LIGO Swap.
- Training schedule: not stated.
- Pseudo-labelling: not stated.
- Inference: not stated.
- Reported effects: zebra mixup "+0.001".
- What did not work: not stated.
- Compute: not stated.

#### 8. [NVIDIA] KAGRA, cpmpml part (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275433)
- Front end: data multiplied by 1e19 (1e21 later) for FP16; nnAudio CQT as first layer: sr = 2048, hop_length = 5, fmin = 22, fmax = 22*16, bins_per_octave = 8, n_octaves = 4, window=('kaiser', 14), filter_scale 1 (fscale = 2 in few models); CWT similar; 3 CQTs stacked on frequency (96xL, L = 820); divided by NEG (mean negative image), "quite better than whitening"; log scaling; sides cropped; optional mask channel; resize to multiples of 16 (e.g. 1x96x768).
- Model / backbone: efficientnet_v2s_s and efficientnet_v2_m from timm. Pretrained weights: not stated.
- Head / pooling: not stated.
- Label handling: not stated.
- Loss: BCEWithLogitsLoss.
- Augmentations: those of the augmentation part plus random time shift.
- Training schedule: Adam, OneCycleLR; retraining helped, best model "went through 4 training cycles"; pytorch.cuda.amp.
- Pseudo-labelling: non rounded teacher predictions on test concatenated to training fold.
- Inference: second-level logistic regression on logits, scipy optimize on ranked predictions, XGBoost on ranked predictions (averaging them did not help).
- Reported effects: best single public 0.8826 private 0.8805; PL: CV +0.0008, LB +0.0002; ensembling 8826 -> 8832 public LB; fscale = 2 "improves a bit".
- What did not work: generating extra positives (calibration); Resnet34 (and "speedup was only 2x"); triplet models (backbone per detector); detectors as RGB channels; 1D models briefly.
- Compute: GPU V100 (RT cores via multiple-of-16 shapes).

#### 9. Young for you
- no writeup found.

#### 10. Alex&Myles&Coolz&Jonny (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/alex-myles-coolz-jonny-10th-place-solution-cwt-1d-)
- Front end: CWT/CQT on-the-fly, 488x512; then CWT replaced by "a multiple layers 1D Conv, the same size as CWT"; bandpass varied across models.
- Model / backbone: Resnet34/EfNet. Pretrained weights: not stated.
- Head / pooling: not stated.
- Label handling: not stated.
- Loss: not stated.
- Augmentations: trim to (3, 3904), random shift +- 65; random shift each channel +- 5; random turn off one channel; random switch channel of two waves (target=0 only).
- Training schedule: CWT model 1/5 fold, 5 epochs; 1D-conv-frontend model 20 epochs; fine-tune with full data 5 epochs.
- Pseudo-labelling: not stated.
- Inference: ensemble of 10 models with different parameter sets (bandpass, time shift, random channel off), then with other models.
- Reported effects: CWT + CNN: valid_auc 0.87x; 1D conv frontend: 0.880x; single 0.8790/0.8808 (private/public); 10-model ensemble 0.8803/0.8818; with other models 0.8816/0.8828 (not chosen).
- What did not work: making CWT trainable directly.
- Compute: Tensorflow and TPU.

### Per-writeup technique blocks (rank > 10)

#### 11. Hoyeol Sohn (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/hoyeol-sohn-11th-place-brief-solution)
- Front end: bpf 30-500 and bpf 25-1020 (two preprocessings). Model: 1DCNNs with residual connection and dilated/standard convolution, ~24 layers, ~2M parameters (v1, v2). Augmentation: mixup.
- Effects: v1 cv 8800 lb 8800; v1 + v2 average cv 882x public 882x; with preprocessing 1,2 cv 883x public 8830; whole dataset public 8833; stacking with a public CQT model (cv875x) public 8836.
- Not stated: head, labels, loss, schedule, pseudo-labels, TTA, failures, compute.

#### 12. SiN Nakaism924, hirune part (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/sin-nakaism924-12th-place-solution-sin-nakaism924)
- Front end: divide waves by 4.6152116213830774e-20; nnAudio CQT with window randomly flattop, blackmanharris or nuttall (also TTA), plus CWT; spectrograms combined along frequency as one channel; resize 384x512; dataset mean/std normalisation.
- Model / training: timm tf_efficientnet_b4_ap, Adam, Lr 0.001, CosineAnnealingLR; reused SETI code.
- Augmentation: mixup before spectrogram `x = x1 + x2`, `y = y1 + y2 -(y1*y2)`; random roll in time.
- Pseudo label: "some improvement, but not a lot". Ensemble: stacking 137 models (incl. 1dcnn, swin, efficientnet b5-8) with NN or XGB, "significant score increase".
- Not stated: head, loss, numbers per technique, failures, compute.

#### 13. solvers club, 4Curry&1Lasagna (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/solvers-club-4curry-1lasagna-13th-place-solution)
- Front end: tukey(4096, 1/4) window, Butterworth bandpass (order 4, 24 to 364 Hz) scaled by sqrt((hf - lf)/1024), FFT divided by running-mean |FFT| of target=0 samples (DET), iFFT. Inputs: 3 channel native, 6 permutations of horizontally stacked detectors, CQT+CWT (6 channels), Double CWT; "Parallel" = two CNN backbones with concatenated GAP outputs + two FC layers.
- Augmentation: random channel shuffle, random rolling. Training: stratified 5-fold.
- Ensemble: ~50 models, best single 0.8808; weighted averaging 0.8823 public (0.88047 private); sklearn MLP stacking 0.8830 (0.88133 private); LGB/logistic stacking and top-10/top-20 selections worse.
- Compute: Solvers Club GPUs. Regret: no 1D CNNs.
- Not stated: backbones by name, loss, pseudo-labels, TTA.

#### 15. Fumihiro Kaneko (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/fumihiro-kaneko-15th-place-solution)
- Front end: whitening with average PSD over all noise samples per site; CQT with `filter_scale = 8/bins_per_octave`, (fmin, fmax)=(20, 1024), abs and angle parts; Log STFT also.
- Model: simple Conv2D net, effnet b0 / b3; GeM fixed power 3.
- Augmentation: pad + random horizontal crop time shift; mixup.
- Effects: time shift "ROC +0.002"; fixed GeM p=3 vs trainable "ROC +0.001"; b0 Log STFT 256x513 0.8760; b0 CQT 181x513 0.8768; b3 CQT 181x1024 0.8797; b3 CQT 273x1024 0.8802 (PB). Final: ensemble of Log STFT/CQT models.
- Not stated: loss, schedule, pseudo-labels, compute. "other complex approaches did not work well". Code: https://github.com/Fkaneko/kaggle_g2net_gravitational_wave_detection

#### 18. hengck23 (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275318)
- Front end: learnable CQT (cqt_kernel_real/imag as nn.Parameter, window fixed); bandpass "a necessity", tapering "good to have"; no whitening ("I cannot get whitening to work").
- Model: resnet34. Training: first epoch with trainable=False, then trainable=True; shifted waves as train augmentation so TTA works.
- Effects: learnable CQT + resnet34: "CV in the range of 0.880 and LB in the range of 0.881"; final private/public 0.8806/0.8822.
- Compute: HP Z8 with two Quadro RTX 8000.
- Not stated: head, loss, schedule details, pseudo-labels, ensemble.

#### 19. We did it? (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/we-did-it-19th-place-solution)
- Front end: standardisation with whole-dataset statistics; 5 channels (H, L, V, H+L, H-L); CQT1992v2(sr=2048, fmin=20, fmax=1024, hop_length=8or4, window="flattop"), resize 276x513 or 207x513; 1D: butter(6, (35, 800)) bandpass.
- Models: resnet34d 0.8794 oof / 0.8797 private; tf_efficientnet_b2_ap 0.8802 / 0.8803; tf_efficientnetvv2_b1 0.8800 / 0.8800; tf_efficientnet_b2_ap 0.8801 / 0.8800; resnet34 0.8787 / 0.8786; 1dCNN (public kernel) 0.8753 / 0.8769.
- Augmentation: add a random sample (a negative for positives), target 1 if either positive (p 0.5); ShiftScaleRotate (scale_limit 0.2or0.3 2D, 0.1 1D); 1D random invert (x -1).
- Pseudo label: high-LB submission as soft label. Inference: TTA same as train augs; OOF weight optimisation: 6 models CV 0.8812, Private LB 0.8805.
- Not stated: loss, schedule, failures, compute.

#### 21. Neutron Net (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/neutron-net-notes-on-g2-comp)
- Scale: 96 full-fold models. Tried (results mostly not quantified): channel shuffle, channel shifting, random noise, shallow 4-layer 1D nets without residual, 2D nets ("couldn't get them to converge as nicely"), real LIGO 3-detector data pretraining ("very messy"), pycbc GW injection in 1d and 2d, injected-parameter regression pretraining, cutout, mixup, trainable CQT, very wide kernels, kernel smoothing, frequency-domain CQT, FD 1D net with 6 channels, bandpassed first-derivative and integrated data, PCA/SVD/FastICA channel augmentations, signal flip x=-x (1D, also TTA), compression/stretching, mean/STD shift TTA, whitening on ~6 s self-concatenated signals ("worked" but no model benefit), autoregression-residual whitening, Swin, Galerkin transformer on 8hz chunks.
- Lesson: abandon what doesn't work quickly. Not stated: final pipeline, numbers, compute ("nice local compute").

#### 23. AfterParty (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/afterparty-23rd-place-solution)
- Front end: CQT only, fmin=20, fmax=1024 or 500 or 600, hop_length=4, bins_per_octave=12, filter_scale=0.5, pad=10; bandpass "crucial"; normalize after CQT; 1D filter order 8 or 5.
- Models: EfficentNet B0/B3/B5 (stride=(1,2) stem in some; InstanceNorm instead of BatchNorm in B0; freeze all but BatchNorm + head first 2 epochs), 1D ResNet + Transformer head (~0.879 LB), 6-layer CNN1d with MLP head.
- Augmentation: random channel shift +-30; Hard MixUp `(wave1 + wave2) / 2` with `max(target1, target2)`; small-std Gaussian noise.
- Training: CosineAnnealing / ReduceLROnPlateau / warm-up + cosine; final low-LR fine-tune without augs "boosted us past 0.88 LB".
- Ensemble: hyperopt blending of 6 2D + 3 1D; "Adding Any 1D model boosted all of our blends".
- Did not work / dropped: dropping confident 1s before fine-tune, InceptionTime + Transformer, 8-layer custom 1D CNN, rexnet_100, EfficientNet-B2, resize to (512,512)/(256,256), 2D channel shuffle, H/V flips, normal MixUp. Not stated: loss, compute.

#### 54. Yuki & schulta & Chizuchizu (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/yuki-schulta-chizuchizu-public-69th-private-54th-s)
- Front end: CQT sr 2048, fmin 20, fmax 500, hop_length 8, bins_per_octave 12, filter_scale 0.7; CWT; 1D bandpass lf=25, hf=500; per-observatory normalisation; spectrograms aligned on channel axis.
- Models: EfficientB7ns 512x512 + Triplet Attention CV 0.87706 / LB 0.8798; EfficientB3ns CWT 256x256 + Triplet Attention 0.87267 / 0.8747; 1dCNN (public kernel + one conv layer) 0.87281 / 0.8769; Swin 384x384 0.86977 / 0.8723; all 5fold.
- Augmentation: shift in x-axis. Worked: SAM optimizer. Not worked: mixup, VQT, SETI pretraining.
- Not stated: loss, pseudo-labels, ensemble method, compute.

#### 72. Omastar (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/omastar-lb61th-pb72th-solution-please-tell-me-your)
- Front end: CWT 256x256 to 640x640, wavelet_width 6 or 8, some with bandpass; CQT tried, CV not improved.
- Models: 21 models: EffNetB7/B5, EffNetV2M, DenseNet201, ResNet34, VitB16, 1dCNN v0 to v5 (PyTorch; best CV 0.8669 LB 0.8759; larger kernels better than stacked small ones).
- Ensemble: OOF ridge weights, LB 0.8807 PB 0.8783; with negative weights forced to [0, 1] LB 0.8808 PB 0.8783; positive-only weights "good for PB".
- Effects: larger model + input "CV:8.765~ LB:0.879~" (EfficientNet b7 512x512 + bpf CV 0.8765 LB 0.8792).
- Did not work: 1d-conv transformer-encoder, autoencoder anomaly detection. Not stated: loss, augs, schedule, compute.

#### 73. brachester (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/writeups/brachester-a-technique-that-worked-for-me-0-001-0-)
- Technique: SNR-mixed batches, 30% low-SNR per batch; SNR proxy = abs(pred - label) of a >=0.87 AUC model with cutoff 0.5.
- Effects: 1D 0.8738 -> 0.8760; B0 0.8749 -> 0.8757; best single B3 0.8783 -> 0.8777 (degraded).
- Did not work: training in decreasing SNR order (overfits "within the first epoch").
- Not stated: front end, loss, schedule, compute.

#### Rank not stated. meaninglesslives, self-supervised (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275390)
- Technique: Barlow Twins self-supervision on raw waveforms; Net 1 sees Hanford/Livingston, Net 2 sees Virgo (detectors as natural augmented views); backbone = public 1D CNN (GeM pool kernel); AdamW instead of LARS.
- Evaluation: frozen backbones, concatenated 3 embeddings, FC layer trained on 10% of train for 4-5 epochs.
- Effect: "scores 0.851 on LB". Not stated: front end filtering, compute. Ideas to try: 2D CNN on CQT features, other 1D nets, augmentations.

#### extra. yassinealouini, "Few things I have learned" (https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/276146)
- Lessons post, rank not stated. Concrete points: fastest baseline was "using TFRecord and TPU via colab pro +"; focusing on 2D models and putting aside 1D models was "in hindsight, was a mistake"; front ends explored were CQT (nnAudio) and CWT; worked in TensorFlow/Keras for the TPU pipeline.
- Not stated: backbone, head, loss, augmentations, schedule, pseudo-labels, inference, CV/LB numbers.

Blocks / writeups found: 24 / 24. Plus a placeholder for rank 9 (Young for you), which has no writeup.

### Repos, papers and external links
- KDL (1st): https://github.com/denisbsu/g2net-generation ; https://pycbc.org/pycbc/latest/html/waveform.html ; public notebook https://www.kaggle.com/mistag/reverse-engineering-create-clean-gw-signals
- EventHorizon (2nd): https://github.com/analokmaus/kaggle-g2net-public
- GOGOGO (3rd): multi-branch detector paper https://www.sciencedirect.com/science/article/pii/S0370269320308327 ; curriculum/SNR paper https://arxiv.org/abs/2106.03741 ; CMA-ES https://github.com/CMA-ES/pycma
- OGOGOG (4th): https://cloud.jarvislabs.ai/
- Fumihiro Kaneko (15th): https://github.com/Fkaneko/kaggle_g2net_gravitational_wave_detection
- hengck23 (18th): learnable CQT gist https://gist.github.com/hengck23/0dd338bed8aad0e98b7477a6f17f9de7
- Yuki & schulta & Chizuchizu (54th): Triplet Attention https://arxiv.org/abs/2010.03045 ; baseline kernel https://www.kaggle.com/scaomath/g2net-1d-cnn-gem-pool-pytorch-train-inference
- solvers club (13th): model list https://drive.google.com/file/d/1cWQpfQw1ghp6ZPqTR6OlmLnPCEe6Sb8r/view?usp=sharing
- meaninglesslives (self-supervised): Barlow Twins https://arxiv.org/pdf/2103.03230.pdf
- yassinealouini (lessons): nnAudio CQT source https://github.com/KinWaiCheuk/nnAudio/blob/e3ad18d4c345806aa42732ffc7b8f60b3ab0e071/Installation/nnAudio/Spectrogram.py#L750 ; TFRecord https://www.tensorflow.org/tutorials/load_data/tfrecord
- Forum: last-hour sharing complaint https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275316 (title only)

## G2Net Detecting Continuous Gravitational Waves (`g2net-detecting-continuous-gravitational-waves`), top 3 only

### Facts
- Opened 2022-10-04, final submission deadline 2023-01-03 23:59 UTC; entry and team-merger deadline December 27, 2022 (API, Timeline page).
- Teams: 936 (API totalTeams).
- Prize: USD 25,000 total: 1st $12,000, 2nd $8,000, 3rd $5,000 (Prizes page). The 3rd-place team is listed as "BearWaves (not prize eligible)" (LB).
- Metric: "area under the ROC curve between the predicted probability and the observed target"; header `id,target` (Evaluation page; API name "Area Under Receiver Operating Characteristic Curve").
- Data: "time-frequency data from two gravitational-wave interferometers (LIGO Hanford & LIGO Livingston)": per sample a set of Short-time Fourier Transforms (SFTs) with GPS timestamps per detector, not always contiguous in time. Noise is "real or simulated"; a simulated continuous wave (CW) signal, if present, lasts the whole duration in both detectors; 8 randomised parameters (sky location, orientation, frequency, spin-down). Signal amplitudes are "one or two orders of magnitude lower than the amplitude of the detector noise" (Data page).
- Train set: "a small example set"; the host expects competitors "will need to generate additional data for training". `train_labels.csv` contains a few files labelled `-1` whose status physicists "are currently unable to determine" (Data page).
- Submission: CSV submission (no Code Requirements page). Daily submissions cap 5 (API).

### Final private leaderboard, top 10
| Rank | Team | Private | Public rank | Writeup |
|---|---|---|---|---|
| 1 | 🐢 Jun Koda (junkoda) | 0.86376 | 2 | yes (375910) |
| 2 | PreferredWave | 0.85545 | 1 | yes (376504) |
| 3 | BearWaves (not prize eligible) | 0.82634 | 5 | yes (376233) |
| 4 | Space Coders | 0.81523 | 3 | yes (376357) |
| 5 | Hidden Neural Layers | 0.81069 | 4 | yes (376022) |
| 6 | Shun_PI | 0.79758 | 6 | yes (375923) |
| 7 | KDL | 0.79060 | 9 | no writeup found |
| 8 | MC Digital | 0.79033 | 7 | yes (376253) |
| 9 | yu4u | 0.78981 | 10 | yes (375897) |
| 10 | anonamename | 0.78864 | 14 | yes (376052) |

Top swapped (1st was 2nd on public, 2nd was 1st on public); the top 10 all came from the public top 14. The outlier climb is 12th place Jungwoo Park, 281st on public.

### Writeups found
14 writeups found.

| Rank | Team | URL | Key idea (one line) |
|---|---|---|---|
| 1 | 🐢 Jun Koda | https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/jun-koda-1st-place-solution-summing-the-power-with | No ML: GPU sum of weighted power along 4000 Doppler templates x frequency x slope lines, then sinc-kernel refinement |
| 2 | PreferredWave | https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/preferredwave-2nd-place-solution-gpu-accelerated-r | GPU (CuPy) random search over f0, f1, alpha, delta maximising mean power; plus last-8-hour identical-noise leak |
| 3 | BearWaves | https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/bearwaves-not-prize-eligible-3rd-place-solution-ho | Deep learning with "infinite" online noise generation matched to each test sample, stacked; plus "creative denoising" leak |
| 4 | Space Coders | https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/space-coders-4th-place-solution-dynamic-programmin | Several curve-finding methods (dynamic programming) unified by one judge metric min(SNR_H1, SNR_L1); no ML |
| 5 | Hidden Neural Layers | https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/hidden-neural-layers-5th-place-solution-stack-slid | Stack-sliding scan plus differential evolution over f1; summing L1+H1 power 0.747 -> 0.804 |
| 6 | Shun_PI | https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/shun-pi-6th-place-solution-simulated-annealing-app | Simulated annealing of the waveform track to maximise summed power; row-wise line-noise removal |
| 8 | MC Digital | https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/mc-digital-8th-place-solution-matched-filter-and-c | PyFstat semi-coherent matched filter (MF only 0.764/0.760) ensembled with a pseudo-labelled CNN by rank tiers |
| 9 | yu4u | https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/yu4u-9th-place-solution-simple-cnn-approach | Simple CNN trained on generated stationary and time-varying noise (random walk, line noise) |
| 10 | anonamename | https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/anonamename-10th-place-solution-cnn-with-pseudo-la | CNN with RobustScaler normalisation, multitask target + frequency, pseudo labels |
| 11 | Volodymyr | https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/volodymyr-11th-place-solution-or-simpler-is-better | pyfstat data checked by adversarial validation (~0.5 AUC), convnext_base_384_in22ft1k classifier |
| 12 | Jungwoo Park | https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/jungwoo-park-12th-place-solution-from-public-281st | 30k pure signals x random noise = 2M combos, single ConvNeXt-Small; public 281st to private 12th |
| 13 | assign | https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/assign-13th-place-solution-plain-machine-learning | chi2-based normalisation, large-kernel + FFT model, training SNR range [6, 10] |
| 20 | Jonathan McKinney | https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/jonathan-mckinney-20th-place-solution-how-i-spent- | ~200k pyfstat samples with test-derived gaps and real-noise statistics |
| 22 | HyeongChan Kim | https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/hyeongchan-kim-22th-place-solution-simulated-cw-si | Signal depth range drives score (10-100 depth: 0.761 LB) plus augmentation study |

### Decision log, 1st place (🐢 Jun Koda)
| Step | Kind | What | Quote from writeup (verbatim, short) | CV / LB numbers |
|---|---|---|---|---|
| 1 | Observation | 120 days of Earth rotation imprints a complex frequency pattern; coherent wave addition needs exact phase | "Adding wave is very delicate, requires very accurate phase patterns" | not stated |
| 2 | Decision | After a month without progress, abandon coherent (wave) summation for power summation | "give up adding the wave and add the power" | not stated |
| 3 | Experiment | Subtract Doppler shift for 4000 signal patterns, weight by amplitude pattern w(t), sum power along 360 intercepts x 241 slopes, take max | "This took 5 days using GPU RTX 3090." | not stated |
| 4 | Experiment | Real-noise normalisation by sigma(t), mask anomalous frequency bins, normalise by sigma(f) | "Some false positives are remaining in my prediction." | not stated |
| 5 | Evidence | Re-sum around the best line with a sinc kernel (width 8, stride 1/8 bin) for 400 templates | "This gives a surprisingly large boost to the public score 0.825 -> 0.848" | public 0.825 -> 0.848; private 0.86376 |
| 6 | Hypothesis | Prediction should depend on noise level; modelled but no gain | "I modeled this effect but could not improve the score." | no gain |

Pipeline summary (Jun Koda): No machine learning, no external data, no leak. Signal frequency and amplitude (total power P(t)) extracted from simulations; data Doppler-corrected for 4000 templates; optimal linear weight w(t) proportional to signal amplitude; power summed along lines (360 frequencies x 241 slopes in [-120, 120] bins per 120 days; full range [-360, 360] not run); maximum taken. Noise: per-time rms normalisation, masking of single-frequency lines, per-frequency rms normalisation. Refinement: sinc-kernel summation around the top line for 400 templates. Output: sigmoid of standardised power sum (equivalent to raw power sum for AUC). Label handling (the `-1` files): not stated. Compute: 5 days on one RTX 3090. Code: https://github.com/junkoda/kaggle_g2net2_solution ; weights notebook https://www.kaggle.com/code/junkoda/optimal-weights-for-signal-to-noise-ratio.

### Decision log, 2nd place (PreferredWave)
| Step | Kind | What | Quote from writeup (verbatim, short) | CV / LB numbers |
|---|---|---|---|---|
| 1 | Observation | NN training struggled; in the last two weeks switched to brute-force search | "in the last two weeks we found that a very simple solution could work: a random search of signals" | not stated |
| 2 | Experiment | Batched CuPy random search over (f0, f1, alpha, delta) using PyFstat velocities, score = sqrt(mean power on track), averaged over L1 and H1 | "It enabled the search of 3276800 points in around 20 seconds per data on NVIDIA V100." | 3 GPU hours train, 2 GPU days test |
| 3 | Evidence | Scores above ~1.541 almost surely positive; fitted parameter priors from high-score test hits (alpha uniform, delta arcsine, f0 Beta(2,2), f1 log-uniform mix) | "which enhanced the performance a lot" | not stated |
| 4 | Experiment | ~1/5 of test has real nonstationary noise: rule-based frequency-peak mask then time-wise normalisation | "It seems most of the strong noises are removed by this preprocessing" | not stated |
| 5 | Evidence | Validation by mean AUC over 5 random seeds on train; synthetic real-noise validation did not correlate | "it did not correlate well with LB, so we focused more on LB scores" | best mean train AUC 0.902940 |
| 6 | Decision | Eight hours before the end, identify real-noise samples sharing identical noise (leak) | "real data in close frequency range might have exactly the same noise" | with leak 0.855/0.849, without 0.835/0.826 (stated pairs; LB private is 0.85545, so the order is private/public UNVERIFIED) |

Pipeline summary (PreferredWave): No neural network in the final solution. Input: squared STFT magnitudes (360 frequency bins x n timestamps) per detector. Search: random sampling of 4 signal parameters from fitted priors, signal frequency track from PyFstat velocities with fixed `tref`, power gathered from the nearest two bins with linear interpolation, score sqrt(mean); prediction = mean of L1 and H1 scores. Noise handling: `remove_freq_peak` row mask (std above 1.1x median and 75th percentile) then time-wise normalisation. Leak: identical noise in nearby frequency ranges among real-noise samples. Label handling: not stated. Compute: NVIDIA V100, ~3 GPU hours (train) and ~2 GPU days (test). Listed improvements not done: better real-data preprocessing, 2-stage search, post-processing, timestamp amplitude differences. Link: https://github.com/cupy/cupy.

### Decision log, 3rd place (BearWaves, not prize eligible)
| Step | Kind | What | Quote from writeup (verbatim, short) | CV / LB numbers |
|---|---|---|---|---|
| 1 | Observation / Decision | Noise is chi-square; generate matching noise online per sampled test image and inject same-frequency signal templates ("infinite training") | "This prevented the model from overfitting to the background noise, and improved the model performance significantly." | not stated |
| 2 | Experiment | Validation set built one-to-one with test, positive ratio .66, signal depth 25 to 50 | "This validation set had good correlation with public LB." | not stated |
| 3 | Experiment | CNNs with large-kernel denoising layers, AE pretraining, Segformer/UNet aux losses, depth scheduling, frequency features | "Signal depth scheduling: start with 10-20 depth and finish with 25-50 depth" | VIT FREQ public 0.779 / private 0.793 |
| 4 | Decision | Hierarchical two-stage Ridge stacking per noise type plus Bayesian-like linear-model averaging, rank-averaged | "This is equivalent to **5th place** without the denoising technique (leak) we will mention below." | public 0.784 / private 0.801 |
| 5 | Observation | Nonstationary test noise was cut from one real-noise chunk, so overlapping frequencies share identical bins | "Four days before the end of the competition we realized that the nonstationary noise test data was generated by taking a large single chunk of real detector noise data" | not stated |
| 6 | Evidence | Subtract matched bins (abs1 - abs2) to get noise-free signal for ~1100 samples, interpolate with model prediction by coverage | "Overall this denoising improved our best ensemble from 0.784 to 0.807 at public LB" | public 0.784 -> 0.807, private 0.801 -> 0.826 |

Pipeline summary (BearWaves): Data: 40k pyfstat images (stationary, non-stationary, glitches) and an "infinite" generator (noise matched to each test sample's mean/variance, 32k to 128k pyfstat signal templates with sqrtSX=0). Preprocessing: temporal synchronisation of the two detectors, time-averaged bins (128 to 720), global or column-wise sqrt normalisation. Models: EfficientNet-B7, ResNeXt50, Inception v4, Xception65, ConvNeXt base, ViT (e.g. vit_large_patch16_224_in21k with frequency/statistics embedding, 30 epochs, lr 1e-4 cosine); UNet EfficientNet-b7 with 3x31 denoising layer, loss BCE x 0.7 + dice x 0.3, 40 epochs; a matched-filter-like classifier using 4096 or 8192 signal templates as convolution kernels into an EfficientNet-b0 head (public 0.768 / private 0.782). Augmentation: H/V flip, time/freq masking, random amplifier. Label handling (the `-1` files): not stated. Pseudo-labelling: not stated. Ensemble: hierarchical Ridge stacking (positive coefficients, large alpha) split by stationary/nonstationary noise, plus 8192-model Bayesian-like averaging over 2048 random 4-fold splits; rank average of three results. Post-processing: leak-based internal denoising (~1100 samples). Did not work: Noise2Noise, Noise2Void, diffusion models, advanced stacking with extra features. Compute: not stated. Links: https://www.kaggle.com/code/analokamus/fast-online-noise-generation/notebook?scriptVersionId=115544433 ; https://www.kaggle.com/code/iafoss/creative-denoising-part-of-top-3-solution/notebook. "Megaconv" and "External denoising" sections are marked WIP in the writeup.

### Per-writeup technique blocks (ranks 1-10)
Front-end bullets here mean SFT handling, power summing, normalisation and signal simulation.

#### 1. 🐢 Jun Koda (https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/jun-koda-1st-place-solution-summing-the-power-with)
- Front end: power |h|^2 of SFTs; Doppler-shift frequency subtracted for 4000 signal patterns; weight w(t) proportional to signal amplitude pattern (from simulations); weighted power summed along lines, 360 frequencies (intercept) x 241 slopes in [-120, 120] (frequency bin / 120 days); max taken. Normalisation: h / sigma(t), mask anomalously large frequency bins, divide by remaining sigma(f). Refinement: sinc kernel width 8, stride 1/8 frequency bin, around the largest-power line for a subsample of 400 templates.
- Model / backbone: none ("No machine learning").
- Head / pooling: max over templates x frequencies x slopes.
- Label handling: not stated (`-1` files not discussed).
- Loss: not applicable (no training).
- Augmentations: not applicable.
- Training schedule: not applicable.
- Pseudo-labelling: none; "No use of external data or leakage".
- Inference: sigmoid of standardised power sum (same ranking as raw sum).
- Reported effects: sinc-kernel follow-up: public 0.825 -> 0.848.
- What did not work: coherent wave (complex Fourier mode) summation; modelling noise-level dependence of the prediction "could not improve the score".
- Compute: "5 days using GPU RTX 3090" for the power sum; full slope range [-360, 360] not run.

#### 2. PreferredWave (https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/preferredwave-2nd-place-solution-gpu-accelerated-r)
- Front end: stft_sq (360 x n_timestamp) power; signal frequency track from (f0, f1, alpha, delta) and PyFstat velocity per timestamp, `tref` fixed; nearest two bins with linear interpolation; score = sqrt(mean power on track); random search with priors alpha Uniform([0, 2 \pi]), delta arcsine(Uniform([-1, 1])), f0 Beta(2, 2) over range extended 20% each side, f1 1/3 from -2 * 10^(Uniform([-11, -9])) and 2/3 from 2 * 10^(Uniform([-11, -8])). Real-noise samples (~1/5 of test): `remove_freq_peak` (median_coeff 1.1, percent 75) then time-wise normalisation.
- Model / backbone: none in final solution (NN attempts abandoned).
- Head / pooling: max over 3276800 random points; prediction = mean of L1 and H1 scores.
- Label handling: train scores above ~1.541 "almost surely positive" used to read parameter priors from test.
- Loss: not applicable.
- Augmentations: not applicable.
- Training schedule: not applicable; validation = mean train AUC over 5 random seeds.
- Pseudo-labelling: none; leak: identical real noise across close frequency ranges, found 8 hours before the end.
- Inference: CuPy batch search, ~20 seconds per data on V100.
- Reported effects: without leak 0.835/0.826, with leak 0.855/0.849; best mean train AUC 0.902940; parameter priors "enhanced the performance a lot".
- What did not work: neural network training; synthetic real-noise validation set "did not correlate well with LB".
- Compute: NVIDIA V100; ~3 GPU hours (train), ~2 GPU days (test).

#### 3. BearWaves, not prize eligible (https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/bearwaves-not-prize-eligible-3rd-place-solution-ho)
- Front end: simulation: 40k pyfstat images (stationary, non-stationary noise, glitches) and "infinite" training: noise generated online from each sampled test image's statistics (chi square background), 32k to 128k pyfstat signal templates (sqrtSX=0) injected at matching frequency. Preprocessing: temporal synchronisation of the two detectors, temporally averaged bins (128 - 720 bins), global mean/std normalisation or column-wise sqrt normalisation.
- Model / backbone: EfficientNetB7, ResNeXt50, Inception v4, Xception65, Convnext base, ViT (`vit_large_patch16_224_in21k`, ImageNet-21k); UNet EfficientNet-b7; matched-filter-like classifier using 4096 or 8192 signal templates as conv kernels + EfficientNet-b0 head.
- Head / pooling: frequency added to output head; frequency/statistics embedding (VIT FREQ); Segformer-style and UNet aux decoders.
- Label handling: not stated.
- Loss: BCE; BCE x 0.7 + dice x 0.3 (UNet); MSE aux for noise-free signal.
- Augmentations: flip / H/V flip, time/freq masking, random amplifier; signal depth scheduling 10-20 -> 25-50.
- Training schedule: VIT FREQ 30 epoch, lr 1e-4, cosine; UNet and MF-like 40 epochs cosine; AE denoising pretraining of large-kernel layers (3x31, 5x15, 5x31, 7x65).
- Pseudo-labelling: not stated.
- Inference: hierarchical ridge stacking (positive coefficients, large alpha) per noise type; Bayesian-like averaging over 2048 random 4-fold splits / 8192 linear models; rank average of three ensembles; leak-based internal denoising (abs1 - abs2 on matched bins) for ~1100 samples, interpolated by coverage.
- Reported effects: VIT FREQ 0.779/0.793; UNet Model03 0.774/0.792; MF-like 0.768/0.782 (public/private); stacking profiles 0.784/0.780 and 0.783/0.798; Bayesian-like 0.784/0.801; final 0.784 public / 0.801 private; denoising public 0.784 -> 0.807, private 0.801 -> 0.826.
- What did not work: Noise to Noise, Noise to Void, diffusion models, advanced stacking with extra features.
- Compute: not stated.

#### 4. Space Coders (https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/space-coders-4th-place-solution-dynamic-programmin)
- Front end: merged power abs(SFT_H1)² + abs(SFT_L1)², optional non-stationary noise correction, optional x2/x4 frequency densification on complex SFTs; dynamic programming (horizontal binning, or restricted slope variations, one inflexion point) for a rough curve; fit (f0 + f1 * t) * (1 + A * cos(phi + w * t)) to get two candidate sky positions; Nelder-Mead refinement on complex SFTs with min(L1, H1) objective and cos i = 1 amplitude weighting.
- Model: no ML. Judge: per-column weighted sum of pixels (window-FFT weights/phase), squared modulus, inverse-variance and amplitude-modulation weighted; keep best parameters across methods.
- Effects: judge metric min(SNR_H1, SNR_L1) best on public; 2 * min + max scored 0.821 private (0.807 public, not kept); high-frequency linear-regression score correction +0.002 to 0.005.
- Not stated: compute, runtimes.

#### 5. Hidden Neural Layers (https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/hidden-neural-layers-5th-place-solution-stack-slid)
- Front end: normalise |SFT|² / std(Re(SFT)); stack-sliding (StackSlide): shift SFTs so the signal sits in one bin, sum powers; scan alpha, delta, differential evolution over f1 (BlackBoxOptim.jl) maximising Power_L1 + Power_H1; glitch isolation during scan.
- Model: no ML in final; logistic function on max power.
- Effects: summing both detectors LB 0.747 -> 0.804; Julia ~240x faster than naive python.
- Did not work: Viterbi-track + Transformer; CNNs (test out-of-distribution, glitches); rolling median normalisation; simple daily/twice-daily modulation filters.
- Compute: ~10 hours for the test set on a 5-year-old Linux desktop, 8 cores; alpha/delta scan ~20 s per sample.

#### 6. Shun_PI (https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/shun-pi-6th-place-solution-simulated-annealing-app)
- Front end: squared amplitude for H1 and L1 summed into a 360*256 image; horizontal line noise removal (row-sum differences, real noise only); per column subtract mean, divide by std^2, rescale; fill time gaps with round(d / 1800 - 1) zero columns; average in time to 256 columns.
- Model: no ML; simulated annealing over f(x) = Asin(vx+θ) + h, A in [-100, 100], v fixed 0.31, score = summed squared amplitude along the track, tens of thousands of steps, restarted several hundred times, kth percentile (k ~90~100).
- Post-processing: weighted average of many SA runs tuned on public LB; rank divided by about 1.1 for real-noise data.
- Effects: line-noise removal "about 0.005"; std^2 division and fixing v "slightly"; single run "LB score above 0.79"; real-noise rank scaling "several points".
- Compute: several hours to a day on a Core i9-9900K CPU.

#### 8. MC Digital (https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/mc-digital-8th-place-solution-matched-filter-and-c)
- Front end: data converted to .sft files; PyFstat SemiCoherentSearch with nsegs=1000; grid search alpha/delta, Optuna for f0/f1, ~600 explorations per sample.
- CNN: "ordinary CNNs", separate models for stationary and non-stationary noise; data: pseudo-labels from test with twoF > 4600 (~1700 samples), synthetic mixes train1 * alpha + train2 * beta (alpha^2 + beta^2 == 1), generated non-stationary noise (public notebook); augs h/v flip, mask, roll.
- Ensemble: MF > 4600 -> score 0.9-1.0, else CNN scaled to 0.0-0.9.
- Effects: MF AUC on 600 train samples 0.8406; MF only private/public 0.764/0.760; threshold 4600 gives 100% precision on train.
- Not stated: backbone, loss, schedule, compute.

#### 9. yu4u (https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/yu4u-9th-place-solution-simple-cnn-approach)
- Front end: online-generated noise: stationary Gaussian (train stats) and time-varying Gaussian (test-image stats) plus random walk and line noise; pyfstat signals pre-generated and inserted with probability 0.5; timestamp gaps reproduced by deleting data.
- Model: UNet predicting signal position in time-frequency plus signal existence.
- Not stated: backbone, loss, schedule, scores, compute.

#### 10. anonamename (https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/anonamename-10th-place-solution-cnn-with-pseudo-la)
- Front end: PyFstat data (gap noise 3000, nonstationary noise 2983, signal 5400, depth [1, 50]); RobustScaler on squared amplitudes; timestamp alignment to (2, 360, 5760), moving average to (2, 360, 127); clip channel with larger max; global standardisation.
- Model: tf_efficientnet_b5_ap (in_chans=2), first conv stride (1,2); heads: target (BCEWithLogitsLoss) + Frequency//50 11-class (CrossEntropyLoss).
- Training: StratifiedKFold 5, AdamW, warmup 0-3 epoch 4e-6 -> 4e-4, cosine 3-100 epoch 4e-4 -> 4e-6.
- Augmentations: mixup (no positive-positive; mixup with test mean), outlier H/V lines, LIGO Swap, Swap with Other Negative, GaussNoise, vertical shift, time/frequency masking, H/V flip.
- Pseudo labels: simulation-type test data only, excluding outlier real data; soft better than hard. TTA: H/V flip. Ensemble: rank averaging (stacking slightly better on private per teammate).
- Not stated: scores per technique, compute. Code: https://github.com/riron1206/kaggle-G2Net-Detecting-Continuous-Gravitational-Waves-10th-Place-Solution

### Per-writeup technique blocks (rank > 10)

#### 11. Volodymyr (https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/volodymyr-11th-place-solution-or-simpler-is-better)
- Front end: pyfstat generation from train timestamps/frequencies (sqrtSX 0.5e-23, Tsft 1800, tukey window), random F1/cosi/psi/phi/Alpha/Delta/h0, off-centre signals; Gaussian duplicates of nonstationary test samples; ~240K samples, adversarial validation ~0.5; preprocessing: binning (128 bins) or Laeyoung normalisation with noise injection.
- Model: convnext_base_384_in22ft1k classification; segmentation models too. Training: Adam + ReduceLROnPlateau; augs HorizontalFlip, VerticalFlip, ChannelShuffle, ShiftScaleRotate (Y only) or Mixup; fine-tune with LR / 10 and fewer augs.
- Inference: 5 folds, 4 flips TTA x 64 noise TTA; ~10-model blend; segmentation fused "Hard" (0.781 public / 0.777 private, overfit) or "Soft" rank sum (final 0.776 public / 0.781 private); single convnext 0.764 public / 0.785 private (not selected).
- Not stated: loss, compute beyond "several hours" inference.

#### 12. Jungwoo Park (https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/jungwoo-park-12th-place-solution-from-public-281st)
- Front end: 30k pure signals (sqrtSX=0), randomly flipped and stretched, combined with random noise backgrounds into 2m combinations.
- Model / training: ConvNeXt-Small, 5 epochs, AdamW, lr=3e-4 cosine, batch size=128; augs random vertical and horizontal shuffling, flips, virtual horizontal lines and beams; TTA 4-way flips.
- Effects: convnext-small public 0.76 / private 0.78; convnext-tiny 0.757 / 0.78; many-model ensemble "bad". Code: https://github.com/affjljoo3581/G2Net-Detecting-Continuous-Gravitational-Waves
- Not stated: loss, compute.

#### 13. assign (https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/assign-13th-place-solution-plain-machine-learning)
- Front end: Fnormalize (complex -> sum of squares, divide by frequency sum, chi2) + Pnormalize (scale by the 0.999 quantile vs normal); PyFstat Gen1/Gen2 parameter ranges (Gen2 psi [-pi/4, pi/4), phi [0, 2pi)); training SNR range [6, 10]; train/ used only as validation.
- Model: large-kernel model with FFT convolution; dense stem instead of depth-wise per-detector conv; weight decay 1e-3 on the large-kernel layer; EMA; 256 batches of 64k samples reused 32 times.
- Effects (private/public): Pnormalize only 0.766/0.739 -> F+P 0.770/0.751; Gen1 0.761/0.747 -> Gen2 0.770/0.756 -> + dense stem 0.771/0.760 -> + EMA 0.773/0.761; wd 1e-4 0.756/0.743 vs 1e-3 0.761/0.747.
- Did not work: gaps filled with noise (unstable); SNR [5,10] and [6, 15] worse than [6, 10]. Not stated: loss, compute (tip: tmpfs for PyFstat).

#### 20. Jonathan McKinney (https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/jonathan-mckinney-20th-place-solution-how-i-spent-)
- Front end: 20k pyfstat signals with test-based gaps, real-type data sampled from test statistics, signal added by power ratio (ignoring h0); fill time to 5760, line/spot noise cleaned, gaps filled with surrounding noise level, |x| plus H1 x conj(L1), mean-reduced to 360x360, normalised.
- Model: tf_efficientnet_b5_ns, 20-30 epochs, 5 folds, Adam, cosine, batch=32*4, ~200k samples; mixup "required"; TTA over gap-fill noise seeds; blend with a public large-kernel 0.761 kernel.
- Did not work: power-fraction regression, replknet, larger images (360x720, 360x1440), denoising VAE, Stable diffusion VAE, resnet18, ViT variants, large_kernel w/o avgpool, separate fake/real training, noise aug, BiLSTM + Conv, external real data matching, pyfstat MCMC/grid search, test-overlap denoising. Wrongly disregarded: per-time-point normalisation.
- Not stated: scores per technique, compute.

#### 22. HyeongChan Kim (https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/writeups/hyeongchan-kim-22th-place-solution-simulated-cw-si)
- Front end: Laeyoung `normalize` function (+0.02 CV/LB vs power spectrogram), time-mean to (360, 360); 100K simulated samples (50K/50K), signal depth uniform 10 to 100, cosi uniform (-1, 1).
- Model: convnext (best among effnet, nfnet, resnest, convnext, vit); ensemble mostly convnext-xlarge plus eca-nfnet-l2, efficientnetv2-xl, weights by LB.
- Augmentations: v/hflip, shuffle channel, freq-axis shift, denoise (subtract corresponding noise), Gaussian N(0, 1e-2), mixing with other noise, vertical line artifacts, SpecAugment, `or` mixup (alpha 5.0). CV: pair stratified 8 folds. Pseudo label (smooth label), TTA.
- Effects: depth 10 ~ 50: 0.73x ~ 0.74x; 10 ~ 80: 0.75x; 10 ~ 100: 0.761 LB; selected LB 0.768 PB 0.771; best unselected PB 0.778 (LB 0.766).
- Did not work: seg + cls head (0.6 * bce + 0.4 * dice, unstable), more `cosi == 0` samples, swap with random negatives, random resized crop, large-kernel stem. Not stated: compute.


Blocks / writeups found: 14 / 14.

## BirdCLEF 2022 (`birdclef-2022`)

### Facts
- Opened 2022-02-15 (API; Timeline page "February 15, 2022 - Start Date"). Entry and team-merger deadline May 17, 2022; final submission deadline 2022-05-24 23:59 UTC (API, Timeline page).
- Teams: 801 (API totalTeams). The overview paper also says "1,019 participants (801 teams) from 62 countries" and "23,352 runs" (CLEF overview, 3180_paper-154). The Kaggle host recap says "1,019 participants making a submission on 807 teams" (host recap 327565); team papers 161 and 174 also say "807 teams". The 801 vs 807 gap is likely the post-competition disqualification clean-up the recap mentions (UNVERIFIED).
- Prize: USD 10,000 total (API). 1st $2,500, 2nd $1,500, 3rd $1,000, plus an optional "Best working note award": the top two working notes get "GCP cloud credit funds of $2,500 each" (Prizes page). The two working-note winners were Conde & Choi and Miyaguchi et al. (DS@GT) (forum 333581).
- Metric (API name "Weighted Categorization Accuracy"): "a metric that is most similar to the macro F1 score". Only a subset of species is scored per audio file; "After dropping all of the un-scored rows we technically run a weighted classification accuracy with the weights set such that all of the species are assigned the same total weight and the true negatives and true positives for each species have the same weight." "For offline cross validation purposes, the macro F1 is the closest analogue to the actual metric." Submission is a True/False `target` per `row_id` = soundscape, bird, 5 s end time (Evaluation page). The overview paper describes it as "a weighted variant of the macro-averaged F1-score, which weighted all target classes equally", with weights chosen so that "a) the total weight of positive and negative samples for each species is equal, and b) the total weight for each species is equal"; "this weighting strongly emphasizes recall over precision" (CLEF overview).
- Scored species: 21. Overview paper: "a total of 21 scored bird species, 15 species endemic to the Hawaiian Islands and 6 introduced species"; the list is in `scored_birds.json` (Data page). Only the species for which every vocalization in a file was annotated are scored for that file (CLEF overview).
- Training data: Xeno-canto focal recordings, "more than 14,800 recordings covering 152 species" (CLEF overview); downsampled to 32 kHz, ogg; `train_metadata.csv` with `primary_label`, `secondary_labels` ("An empty list does not mean that no background birds are audible"), `rating` 0.0 to 5.0 (Data page). The 3rd-place paper counts "15182 training samples, containing 152 classes" (paper-170); paper-168 counts 14850 samples. Many scored species are tiny: Miyaguchi et al. note "some bird species only had a mere two training recordings" (CLEF overview); `maupar` "appears only in one file" (5th place writeup).
- Test data: hidden; "approximately 5,500 recordings", each about 1 minute (Data page). Overview paper: "5,356 one-minute soundscapes (amounting to approximately 90 hours of recordings)" from LOHE (University of Hawai'i at Hilo) at 7 sites on Hawai'i, Maui and Kaua'i, recorded with Song Meter SM2 or SM4 at varying settings (CLEF overview). Public/private split 16%/84%: "880 audios" public (paper-161), private "4620 recordings" (paper-174). In the test data "about one third of segments contained at least one target species" (CLEF overview).
- No labelled soundscapes for the scored species were given (17th place: "there were no soundscapes with labels given for this competition"). Only one test soundscape downloadable (Data page).
- Baseline: all-False submission scores 0.5112 private (0.4849 public); "665 teams managed to score above this threshold" (CLEF overview).
- Code competition: CPU notebook <= 9 hours, GPU notebook <= 9 hours, internet disabled, "Freely & publicly available external data is allowed, including pre-trained models", output `submission.csv` (Code Requirements page).
- Daily submissions cap: 5 (API).
- External pretrained models: the host's own BirdNET was ruled usable; the host answered on GitHub issue 40 that "we won't enforce the "non-commercial" clause in the license for BirdCLEF, and you can use BirdNET in your submissions" (quoted in 2nd place writeup).

### Final private leaderboard, top 10
| Rank | Team | Private | Public rank | Writeup |
|---|---|---|---|---|
| 1 | KDL | 0.8527 | 2 | [327047](https://www.kaggle.com/competitions/birdclef-2022/writeups/kdl-1st-place-solution-models-it-s-not-all-birdnet) |
| 2 | LeonShangguan | 0.8438 | 1 | [326950](https://www.kaggle.com/competitions/birdclef-2022/writeups/leonshangguan-public-1-private-2-private-7-8-poten) |
| 3 | UEMU & slime | 0.8126 | 4 | [327193](https://www.kaggle.com/competitions/birdclef-2022/writeups/uemu-slime-3rd-place-solution) |
| 4 | =( | 0.8037 | 3 | [326987](https://www.kaggle.com/competitions/birdclef-2022/writeups/4th-place) |
| 5 | Common Kestrel | 0.8004 | 10 | [327044](https://www.kaggle.com/competitions/birdclef-2022/writeups/common-kestrel-5th-place-solution) |
| 6 | shinmura0 | 0.8000 | 6 | [327187](https://www.kaggle.com/competitions/birdclef-2022/writeups/shinmura0-6th-place-solution-human-in-the-loop) |
| 7 | Iafoss | 0.7964 | 30 | [326973](https://www.kaggle.com/competitions/birdclef-2022/writeups/iafoss-7th-place-solution) |
| 8 | Kolya Forrat | 0.7906 | 18 | [327019](https://www.kaggle.com/competitions/birdclef-2022/writeups/kolya-forrat-8th-place-solution-and-gold-on-last-a) |
| 9 | FLY | 0.7898 | 12 | [326968](https://www.kaggle.com/competitions/birdclef-2022/writeups/fly-9th-place-summary) |
| 10 | yuvaramsingh | 0.7860 | 37 | no writeup found |

Shake-up was small at the very top: the private top 4 are exactly the public top 4 reshuffled (1st was 2nd on public, 2nd was 1st, 3rd was 4th, 4th was 3rd). Lower in the gold zone it was large: Iafoss climbed 30 to 7, yuvaramsingh 37 to 10, Kolya Forrat 18 to 8, Tamo 32 to 14, while Blablabla fell 5 to 12 and BirdsStandWithUkraine 7 to 13. The leaderboard was re-ranked after disqualifications ("due to one team being disqualified, we managed to actually get the last gold spot", 11th place), which is why several writeup titles carry a rank one higher than the API rank (13 titled "14th", 34 titled "35th", 43 titled "44th").

### Writeups found
21 writeups found (LB-linked), plus 4 extra forum sources and 4 title-only forum threads.

| Rank | Team | URL | Key idea (one line) |
|---|---|---|---|
| 1 | KDL | https://www.kaggle.com/competitions/birdclef-2022/writeups/kdl-1st-place-solution-models-it-s-not-all-birdnet | Final blend of BirdNET plus four members' models; this post covers one member's SED (effnet-b3 / nfnet-l0, first stride 1x1, 15 s chunks, pretrain 2021+2022 then finetune on scored-bird files). |
| 2 | LeonShangguan | https://www.kaggle.com/competitions/birdclef-2022/writeups/leonshangguan-public-1-private-2-private-7-8-poten | Final sub = host's BirdNET-Analyzer with species list edited to the 20 overlapping scored birds + post-processing; own SED/CNN pipeline (0.79 private) not selected. |
| 3 | UEMU & slime | https://www.kaggle.com/competitions/birdclef-2022/writeups/uemu-slime-3rd-place-solution | Bird split: CNN+SED with BCE for 14 birds with >= 10 samples, SED with focal loss for 7 rare birds; per-group thresholds. No BirdNET. |
| 4 | =( | https://www.kaggle.com/competitions/birdclef-2022/writeups/4th-place | Reran own 2020/2021 pipeline: train on all birds then finish on 21; per-species LB thresholds. |
| 5 | Common Kestrel | https://www.kaggle.com/competitions/birdclef-2022/writeups/common-kestrel-5th-place-solution | Reimplementation of BirdCLEF 2021 2nd place CNN; hand-cut minority-class files in Audacity; per-class 90th-percentile thresholds. |
| 6 | shinmura0 | https://www.kaggle.com/competitions/birdclef-2022/writeups/shinmura0-6th-place-solution-human-in-the-loop | Human-in-the-loop verification of 2,000 clips; heavy post-processing incl. per-file threshold lowering (public 0.79 to 0.84). |
| 7 | Iafoss | https://www.kaggle.com/competitions/birdclef-2022/writeups/iafoss-7th-place-solution | Constant-Q transform front end, sequence model with transformer + attention head, multistep PL training with Rainforest noise. |
| 8 | Kolya Forrat | https://www.kaggle.com/competitions/birdclef-2022/writeups/kolya-forrat-8th-place-solution-and-gold-on-last-a | Manual trimming of no-bird segments, class-weight multiplication at inference, last-day pseudo-label filtered model. |
| 9 | FLY | https://www.kaggle.com/competitions/birdclef-2022/writeups/fly-9th-place-summary | SED effnet-b5 + resnest classifier with OOF-modified soft targets; ensemble by product, top 33% set True. |
| 11 | Kakapoo | https://www.kaggle.com/competitions/birdclef-2022/writeups/kakapoo-11th-place-solution | Five 2021-2nd-place-style CNNs; top-K percentile threshold 0.78; shifted-window and per-soundscape boosting post-processing. |
| 13 | BirdsStandWithUkraine | https://www.kaggle.com/competitions/birdclef-2022/writeups/birdsstandwithukraine-few-words-about-14th-place-s | TF multiclass + multilabel EfficientNets on mel/PCEN with AutoPool; reimplemented the metric as balanced accuracy. |
| 15 | furu | https://www.kaggle.com/competitions/birdclef-2022/writeups/furu-15th-place-summary | Pretrain on 2020/2021/2022 non-scored birds then finetune on scored; voting re-weighting to catch rare-bird TPs. |
| 17 | Ari + Enzo | https://www.kaggle.com/competitions/birdclef-2022/writeups/ari-enzo-simple-17th-place-solution-0-81-public-0- | 2021 2nd-place pipeline with spectrograms resized to 256 x 512 (+0.01). |
| 19 | pnq | https://www.kaggle.com/competitions/birdclef-2022/writeups/pnq-19th-place-solution-single-cnn-model | Single ResNeSt50 with nocall-detector-weighted loss, taxonomy (family/order) auxiliary heads, artificial soundscapes for model selection. |
| 23 | bilzard | https://www.kaggle.com/competitions/birdclef-2022/writeups/bilzard-23th-place-solution | Author-grouped validation on held-out scored birds; PANNs + PaSST with distillation; per-group quantile thresholds. |
| 34 | sqrt4kaido | https://www.kaggle.com/competitions/birdclef-2022/writeups/sqrt4kaido-35th-experiment | Experiment log: PANNs+LSTM, STFT Swin SED, CMO oversampling, imbalance losses; CV never correlated with LB. |
| 43 | Kinosuke | https://www.kaggle.com/competitions/birdclef-2022/writeups/kinosuke-44th-place-solution | 2021 SED starter with rare-class oversampling and a 153rd "nocall" class from ff1010bird. |
| 50 | Node | https://www.kaggle.com/competitions/birdclef-2022/writeups/node-50th-place-solution | GeM-pooled ResNet101d/ResNeXt50 with SAM optimizer; logical-OR ensemble of thresholded predictions. |
| 65 | Enemy PIDGEY used SAND-ATTACK | https://www.kaggle.com/competitions/birdclef-2022/writeups/enemy-pidgey-used-sand-attack-65th-place-writeup-b | SED ensemble; focal loss alpha 0.75, gamma 5 gave "a huge boost" and CV/LB correlation. |
| 70 | Lovely Bird | https://www.kaggle.com/competitions/birdclef-2022/writeups/lovely-bird-70th-place-solution | 5 s training, percentage-based threshold. |
| 571 | thacrobatheskis | https://www.kaggle.com/competitions/birdclef-2022/writeups/thacrobatheskis-571st-place-solution | From-scratch 1D conv over time on linear-frequency log spectrograms; reflections on threshold sensitivity. |
| extra | Kaggle host (addisonhoward) | https://www.kaggle.com/competitions/birdclef-2022/discussion/327565 | Host recap: 5,478 joined, 1,019 submitted, 807 teams, 23,352 submissions, 62 countries; DQ clean-up; "The winning submission was made in the final 16 hours!" |
| extra | syamoji141chan (furu team) | https://www.kaggle.com/competitions/birdclef-2022/discussion/327065 | "A Journey of Hand Labeling": released hand-label dataset (primary + up to three birds per 5 s) and labelling notebook. |
| extra | jingwora1 | https://www.kaggle.com/competitions/birdclef-2022/discussion/327744 | Gold-zone solution and code summary table (ranks 1 to 11, links to code / GitHub). |
| extra | stefankahl (host) | https://www.kaggle.com/competitions/birdclef-2022/discussion/333581 | Best working note award: Conde & Choi, and Miyaguchi et al. (DS@GT); lists the other three notes. |
| title only | (forum) | https://www.kaggle.com/competitions/birdclef-2022/discussion/323201 | "LB probe result: Estimated call rate for test soundscape is about 90%" (not fetched). |
| title only | tatamikenn | https://www.kaggle.com/competitions/birdclef-2022/discussion/322419 | LB hack thread (not fetched). |
| title only | tatamikenn | https://www.kaggle.com/competitions/birdclef-2022/discussion/322606 | LB hack thread (not fetched). |
| title only | (forum) | https://www.kaggle.com/competitions/birdclef-2022/discussion/313073 | "Overfitting Public LB and Shakeup" (not fetched). |

Who used BirdNET (exact, from the files): KDL (1st) "in our final blend we have used BirdNet along with other models" (the writeup does not say how BirdNET was weighted or which species it covered). LeonShangguan (2nd) used BirdNET-Analyzer as their final selected submission. UEMU & slime (3rd) "we didn't use BirdNet model". =( (4th) does not name it but says "It's sad that a model trained on non-public data won". BirdsStandWithUkraine (13th) says "the host solution is the best". No other writeup mentions it. Paper-161 Table 1 lists "BirdNet" at 0.85 public / 0.78 private. The overview paper's results section does not mention BirdNET use by any team (it is cited only as reference [7]).

### Decision log, 1st place (KDL)
Note: this writeup covers only one member's (vladimirsydor) models; the BirdNET component and the models of @ivanpan, @realsleim and @selimsef are not described in it.

| Step | Kind | What | Quote from writeup (verbatim, short) | CV / LB numbers |
|---|---|---|---|---|
| 1 | Decision | Reuse tattaka's BirdCLEF 2021 4th-place SED architecture | "I was using SED architecture, proposed and used by @tattaka" | not stated |
| 2 | Decision | Change first conv stride for higher-resolution CNN output (trick from SETI) | "I have changed the first stride from (2,2) to (1,1)" | not stated |
| 3 | Hypothesis | Imbalance (esp. scored birds) needs weighted sampling and loss | "in order to cope with unbalanced dataset (especially for `scored_birds`)" | not stated |
| 4 | Decision | Two-stage training: pretrain 2021+2022, finetune on files containing a scored bird | "Take samples which contain scored_bird in primary_label OR secondary_labels" | not stated |
| 5 | Experiment | Two inference modes: tattaka AND-rule of 5 s / 15 s vs 15 s input with head on centred 5 s | "Overall second option worked better for me" | not stated |
| 6 | Experiment | Fixed threshold vs quantile threshold | "For solo model (5 folds) second worked better and for ensembles first worked better" | fixed optimum 0.2 to 0.3; quantile_tresh 0.25 |
| 7 | Evidence | Per-backbone results, 5 folds | "eca_nfnet_l0: Val = 0.88640918; Public = 0.82; Private = 0.78" | b3_ns Val 0.8789 / Pub 0.82 / Priv 0.78 |
| 8 | Decision | Final blend includes BirdNET plus all members' models | "in our final blend we have used BirdNet along with other models" | team private 0.8527 (API), public rank 2 |
| 9 | Observation | not stated (no explicit observation about data driving a choice) | not stated | not stated |

**Pipeline summary (1st, this member's part).** SED (tattaka 2021 style) with `tf_efficientnet_b3_ns` and `eca_nfnet_l0` backbones, first stride (2,2) changed to (1,1). Front end: sample rate, mel parameters not stated; trained on 15 s chunks. Head: SED head, BCE on clipwise logits; at inference, 15 s input but head applied to the centred 5 s of the CNN feature map and max over framewise output. Loss: plain BCE on `clipwise` logits, with class weights (by `primary_label`) in both sampler and loss. Augmentation: GaussianNoise, PinkNoise, "OR Mixup on waveforms", background noise (ESC-50 for training; ESC-50 + nocall from 2021 soundscapes for finetuning). Labels: secondary labels used; validation metric over `[primary_label] + secondary_labels` restricted to scored birds; `maupar` split into 5 samples for OOF (the repo README says manually chunked maupar clips were published as a dataset). Pseudo-labelling: not stated. Post-processing: fixed threshold 0.2 to 0.3 (best for ensembles) or quantile threshold 0.25 (best for single 5-fold model); naive SWA of the 3 best checkpoints. Ensemble: final blend of BirdNET and four members' models (size not stated). Compute: not stated. 5-fold stratified CV.

### Decision log, 2nd place (LeonShangguan)
The title "[Public #1 Private #2] + [Private #7/8 (potential)] solutions. The host wins." means: the selected submission that finished Private #2 (Public #1) was the host's own BirdNET model (BirdNET-Analyzer, by host Stefan Kahl) with the label list edited and post-processing added; the team's own trained ensemble, which they did not select, scored 0.79 private, which they estimate "should rank 7-8". "The host wins" because the host's model beat their own (BirdNET ran on CPU in under 2 h; their own took about 8 h on GPU).

| Step | Kind | What | Quote from writeup (verbatim, short) | CV / LB numbers |
|---|---|---|---|---|
| 1 | Experiment | Own pipeline from kaerunantoka's public notebook + last year's 2nd place | "Our first solution is based on @kaerunantoka 's" | not stated |
| 2 | Decision | Neighbour-window post-processing for own models | "if a bird is detected in the previous or next 5s, we will rank the probs and add the top5 bird species" | not stated |
| 3 | Evidence | Own pipeline would have placed 7-8 | "as it scores 0.79 in private, it should rank 7-8." | private 0.79 |
| 4 | Observation | Host mentioned BirdNET in "Meet the host"; host's BirdNET-Analyzer repo is public | "you will find the host mentioned" | not stated |
| 5 | Observation | Label overlap of BirdNET V2.1 with scored birds | "20 out of 21 scored birds are the same (except aniani)" | 20/21 |
| 6 | Evidence | Host allows BirdNET despite non-commercial licence (issue opened by @ivanpan of KDL) | "you can use BirdNET in your submissions." | not stated |
| 7 | Hypothesis | BirdNET saw public-LB-like data but not private | "I guess the BirdNet was trained on the data for the public leaderboard but not the private one" | "(0.91 --> 0.84; 0.85 --> 0.78)" public to private |
| 8 | Decision | Select BirdNET as final submission after the licence answer | "we didn't originally intend to use this model as a final submission until we notice the issue mentioned above" | private 0.8438 (API); CPU < 2 h vs own 8 h GPU |

**Pipeline summary (2nd).** Final: BirdNET-Analyzer (host's model, checkpoint V2.1 labels), `species_list.txt` modified to the overlapping scored birds (aniani not covered), uploaded as a Kaggle dataset, plus post-processing in their inference notebook (details not given in the writeup). Which of the two "0.91 --> 0.84; 0.85 --> 0.78" pairs is the final sub and which is raw BirdNET is not stated; paper-161 lists 2nd place as 0.9128 / 0.8438 and "BirdNet" as 0.85 / 0.78, consistent with 0.91 being the post-processed final and 0.85 a plain BirdNET run (UNVERIFIED). Own (unselected) pipeline: model backbone not stated; front end "hypers setting (n_fft, n_mels, hop_length) refer to our inference notebook" (not stated in text); loss BCEWithLogits + BCEFocal2WayLoss; augmentation Gain / GainTransition, one of several noise injections (Gaussian, pink, SNR) at p=0.3, AddBackgroundNoise (SNR 0 to 2 dB, p=0.5), Normalize, plus cut mix + mix up; label handling: secondary labels via the kaerunantoka "use-2nd-label" notebook basis (UNVERIFIED that they kept it); pseudo-labelling not stated; post-processing: add top-5 species from neighbouring 5 s windows; ensemble size not stated; compute about 8 h GPU inference.

### Decision log, 3rd place (UEMU & slime)
Rows marked "(paper)" come from Martynov & Uematsu, "Dealing with Class Imbalance in Bird Sound Classification", CEUR Vol-3180 paper-170.

| Step | Kind | What | Quote (verbatim, short) | CV / LB numbers |
|---|---|---|---|---|
| 1 | Observation | OOF comparison of SED-focal vs CNN-BCE by class size | "SED w/ focal-loss performs very differently compared to mentioned CNN trained w/ BCELoss depending on number of training samples" | not stated |
| 2 | Hypothesis | Focal SED is conservative but catches small classes; BCE better for large classes | "SED models w/ focal-loss tend to make more conservative predictions" | not stated |
| 3 | Decision | Bird split at 10 training samples: 14 vs 7 birds | "it's optimal to include birds with number of training samples >= 10 to the Group1" | not stated |
| 4 | Evidence | Split ensemble beats either family alone | "Combine UEMU's SED w/ focal-loss & slime's CNN w/ BCE Loss using bird split" | 0.8532 / 0.8052 vs CNN ens 0.8327 / 0.7898, SED 0.8339 / 0.7823 (public / private) |
| 5 | Decision (paper) | Pseudo-labels from OOF to pick crops for SED second stage | "We think that for good performance of SED models pseudo-labels are crucial" | not stated |
| 6 | Decision (paper) | Hand-cut segments for small classes, oversample to 10 | "This work took 4-5 hours, as it was done only for small classes." | not stated |
| 7 | Decision | Thresholds: 0.05 Group1, skylar 0.35, 91st percentile of OOF non-target for Group2 | "in the end we used 0.05 for Group1 birds, but 0.04 gives >0.82 in private LB" | paper: 0.05 to 0.03 gives 0.8707 / 0.8274 |
| 8 | Decision | Submission selection: best public + low-threshold safe sub | "one is the best public LB and the other one with much lower thresholds to prevent the shake-up" | sub1 0.8750 / 0.8126 (final), sub2 0.8556 / 0.8071 |

**Pipeline summary (3rd).** Two model families. CNN (slime, Group1 only): BirdCLEF 2021 2nd-place CNN (30 s crops reshaped into 6 x 5 s parts per paper-170, inference on 5 s crops), backbones tf_efficientnet_b0_ns, tf_efficientnetv2_s_in21k, resnet34, eca_nfnet_l0; front ends sr 32000 with (2048 win, 512 hop, 0 to 16000 Hz, 256 mels) or (1024 win, 320 hop, 50 to 14000 Hz, 64 mels); BCE loss on union of primary and secondary labels; 40 epochs, Adam 3e-4, cosine; augs mix-up ("the most impactful one"), background noise, spec-augment, cut-mix. SED (UEMU, both groups): tattaka 2021 4th-place SED, backbones seresnext26t_32x4d, resnet34, resnest50, tf_efficientnetv2s; front ends (2048 win, 1024 hop, 200 to 14000 Hz, 224 mels) or (1024 win, 512 hop, 50 to 14000 Hz, 128 mels); 10 to 15 s crops, 30 to 40 epochs, Adam 1e-3; loss BCE2wayloss (Group1) or BCEFocal2WayLoss (Group2); labels primary 0.9995 / secondary 0.5 / other 0.0025; augs GaussianSNR, 2021 nocall soundscapes, spec-augment, random cutmix, random power. External noise: freefield1010, aicrowd2020 and 2021 nocall (writeup); paper-170 lists freefield1010, BirdVox-DCASE-20k and previous-year data. Pseudo-labels: crop times chosen from a pretrained SED's probability distribution (OOF, 4 folds). Hand labels / oversampling for crehon, ercfra, hawgoo, hawhaw, hawpet1, maupar, puaioh. Post-processing: time-smoothing on Group1 (helped public +0.01, not private); thresholds as above. Ensemble: 8 CNN + 8 SED for Group1, 12 SED for Group2. Compute: not stated (paper notes torchaudio GPU mel gave "factor of 10" speed-up over librosa). Discrepancies: writeup "Best private LB (add some models which didn't work on public LB)" is 0.8707 / 0.8274, while paper-170 labels the 0.8707 / 0.8274 row "Lower the thresholds for Group Two birds (0.05 -> 0.03)"; paper-170 also swaps the group names (its "Group One" is the 7 rare birds).

### Per-writeup technique blocks (ranks 1-10)

#### 1. KDL (https://www.kaggle.com/competitions/birdclef-2022/writeups/kdl-1st-place-solution-models-it-s-not-all-birdnet)
Scope: covers only vladimirsydor's models; BirdNET and the other three members' models are in the final blend but not described.
- Front end: 15 s training chunks; sample rate, n_fft, hop, n_mels, fmin/fmax not stated.
- Model / backbone: SED (tattaka, BirdCLEF 2021 4th) with tf_efficientnet_b3_ns and eca_nfnet_l0 (timm names; "ns" = noisy-student ImageNet weights, pretraining source not restated, UNVERIFIED); first stride changed from (2,2) to (1,1). Final team blend also includes BirdNet.
- Head / pooling: SED head; loss on `clipwise` logits; at inference max over framewise output of the centred 5 s.
- Label handling: secondary labels used ("trained model on 15 sec chunks and with secondary labels"); finetune set = samples "which contain scored_bird in primary_label OR secondary_labels"; `maupar` "splitted on 5 samples" for consistent OOF; nocall only as background noise.
- Loss: "simple BCE on `clipwise` logits", with class weights computed by `primary_label` applied in both Dataloader and Loss.
- Augmentations: GaussianNoise, PinkNoise, "OR Mixup on waveforms", BackgroundNoise (ESC-50 for training; ESC-50 + nocall from 2021 soundscapes for finetuning); parameters not stated.
- Training schedule: stage 1 pretrain on 2021 and 2022 data, stage 2 finetune on scored-bird subset; 5-fold stratified CV; 3 best checkpoints (by LB metric and validation loss) weight-averaged ("kind of naive SWA"); epochs, LR, optimizer, batch size not stated.
- Pseudo-labelling / distillation: not stated.
- Inference: option 1 AND rule of 5 s and 15 s clipwise predictions; option 2 (chosen) 15 s input, head on centred 5 s, max(framewise, dim=time). Thresholds: ordinary 0.2 to 0.3, or quantile threshold `quantile_tresh` 0.25 (second better for solo 5-fold model, first better for ensembles); threshold optimised "with step 0.1" on validation. Ensemble members/weights and runtime not stated.
- Reported effects: "tf_efficientnet_b3_ns: Val = 0.87894692; Public = 0.82; Private = 0.78"; "eca_nfnet_l0: Val = 0.88640918; Public = 0.82; Private = 0.78". No per-technique before -> after numbers.
- What did not work: not stated.
- Compute: not stated.

#### 2. LeonShangguan (https://www.kaggle.com/competitions/birdclef-2022/writeups/leonshangguan-public-1-private-2-private-7-8-poten)
Two pipelines: (A) selected BirdNET submission (Private #2); (B) own models, not selected ("Private #7/8 (potential)").
- Front end: (A) BirdNET-Analyzer's own front end, not stated; (B) "hypers setting (n_fft, n_mels, hop_length) refer to our inference notebook" (values not in text).
- Model / backbone: (A) host's BirdNET-Analyzer, checkpoint V2.1 labels (BirdNET_GLOBAL_2K_V2.1); (B) based on kaerunantoka's public notebook and BirdCLEF 2021 second-place solution; backbone not stated.
- Head / pooling: not stated.
- Label handling: (A) `species_list.txt` modified to scored birds; "20 out of 21 scored birds are the same (except aniani)"; (B) not stated beyond the "use-2nd-label" notebook basis (UNVERIFIED that secondary labels were kept).
- Loss: (B) "BCEWithLogits + BCEFocal2WayLoss".
- Augmentations: (B) OneOf[Gain(-15 to 15 dB, p=0.8), GainTransition(-15 to 15 dB, p=0.8)]; OneOf[NoiseInjection(max_noise_level=0.04), GaussianNoise(min_snr=5, max_snr=20), PinkNoise(min_snr=5, max_snr=20), AddGaussianNoise(0.0001 to 0.03, p=0.5), AddGaussianSNR(5 to 15 dB, p=0.5)] with p=0.3; AddBackgroundNoise(min_snr_in_db=0, max_snr_in_db=2, p=0.5); Normalize(p=1); plus "cut mix + mix up".
- Training schedule: not stated.
- Pseudo-labelling / distillation: not stated.
- Inference: (A) BirdNET plus post-processing in their inference notebook (not described), "running on CPU less than 2h inference time"; (B) "if a bird is detected in the previous or next 5s, we will rank the probs and add the top5 bird species to the current detected birds"; about 8h on GPU.
- Reported effects: (B) "it scores 0.79 in private"; public to private drops "(0.91 --> 0.84; 0.85 --> 0.78)" (which run is which is not stated, UNVERIFIED).
- What did not work: not stated.
- Compute: (A) CPU, < 2h inference; (B) "about 8h to run on GPU".

#### 3. UEMU & slime (https://www.kaggle.com/competitions/birdclef-2022/writeups/uemu-slime-3rd-place-solution)
- Front end: CNN: sr 32000, (window 2048, hop 512, fmin 0, fmax 16000, mel_bins 256, power 2, top_db None) and (window 1024, hop 320, fmin 50, fmax 14000, mel_bins 64, power 2, top_db None). SED: sr 32000, (window 2048, hop 1024, fmin 200, fmax 14000, mel_bins 224) and (window 1024, hop 512, fmin 50, fmax 14000, mel_bins 128); crop 10-15s. Paper-170: CNN on random 30 s crops reshaped to 6 x 5 s, inference on 5 s crops (paper).
- Model / backbone: CNN (BirdCLEF 2021 2nd place) with tf_efficientnet_b0_ns, tf_efficientnetv2_s_in21k, resnet34, eca_nfnet_l0; SED (tattaka 2021 4th) with seresnext26t_32x4d, resnet34, resnest50, tf_efficientnetv2s. Pretrained weights source not stated. No BirdNET.
- Head / pooling: CNN per 2021 2nd place (not restated); SED attention head (PANN-like per paper).
- Label handling: CNN: union of primary and secondary labels. SED: "primary label=0.9995, secondary label=0.5000, other=0.0025". Bird split: Group1 14 birds (>= 10 samples), Group2 7 birds (crehon, ercfra, hawgoo, hawhaw, hawpet1, maupar, puaioh). Hand-split files for rare classes; paper: oversample to 10 samples (paper).
- Loss: CNN BCE; SED "BCE2wayloss(Group1), BCEFocal2WayLoss(Group2)".
- Augmentations: CNN: mix-up ("the most impactful one"), background noise (as 2021 2nd), spec-augment, cut-mix ("helped, but just a little"); no temporal mix-up. SED: GaussianSNR, 2021 nocall soundscape data, spec-augment, Random_CUTMIX, random power. External noise: freefield1010, aicrowd2020, 2021 nocall. Paper parameters: mixup p 1.0, alpha 1.0; random power 0.5 to 3; spec-augment drops 2 time and 8 frequency stripes (paper).
- Training schedule: CNN 40 epochs, Adam lr=3e-4, wd=0, CosineAnnealing w/o warm-up, stratified by primary label. SED 30-40 epochs, Adam lr=1e-3, wd=1e-5, CosineAnnealing w/o warm-up, stratified by primary label, 4 folds. Batch size not stated. "We couldn't find a good CV strategy" for SED (settings chosen on public LB).
- Pseudo-labelling: SED crop time "decided ... from the probability distribution estimated by pretrained SED model"; paper: OOF pseudo labels in stage 2, low-confidence secondary labels dropped (paper).
- Inference: thresholds 0.05 for Group1 (skylar 0.35), Group2 per-bird 91 percentile of OOF non-target distribution; time-smoothing on Group1 (2021 2nd place). Ensemble: 8 CNN + 8 SED (Group1), 12 SED (Group2). Runtime not stated.
- Reported effects (public / private): CNN no augs single fold 0.7715 / 0.7278 -> augs 0.7761 / 0.7359; CNN ensemble 0.8327 / 0.7898; SED 4fold BCEFocal2wayloss 0.8339 / 0.7823; bird-split combine 0.8532 / 0.8052; + more CNN and SED-BCE for Group1 0.8750 / 0.8126 (sub1); safe lower thresholds 0.8556 / 0.8071 (sub2); best private 0.8707 / 0.8274. SED-only augmentations: "improved by 0.06 or more in Public LB". Time-smoothing: "+0.01~ on public LB", no help on private. Threshold 0.04 instead of 0.05 for Group1 "gives >0.82 in private LB". UPD ablations: SED-BCE ens 0.8139 / 0.7563, SED-focal ens 0.8507 / 0.8135, CNN-BCE ens 0.8360 / 0.7678.
- What did not work: CNN: augment only scored birds, loss x10 for scored birds, frequency-weighted BCE, PCEN, random power, pitch-shift, coord-conv, "rating" data. SED: mixup, Randomlowpassfilter, pitch shift, PCEN, frequency-weighted BCE, 'rating', 'eBird_Taxonomy_v2021'.
- Compute: not stated.

#### 4. =( (https://www.kaggle.com/competitions/birdclef-2022/writeups/4th-place)
- Front end: not stated (refers to own 2020 and 2021 solutions).
- Model / backbone: own 2020/2021 BirdCLEF models, not restated.
- Head / pooling: not stated.
- Label handling: "First I train on all birds, then I finish training on 21".
- Loss: not stated.
- Augmentations: not stated.
- Training schedule: not stated.
- Pseudo-labelling: not stated.
- Inference: "a different lb threshold for each species".
- Reported effects: "1 fold = 0.78 private lb".
- What did not work: not stated.
- Compute: not stated.

#### 5. Common Kestrel (https://www.kaggle.com/competitions/birdclef-2022/writeups/common-kestrel-5th-place-solution)
- Front end: (1) window_size=1024, hop_size=320, fmin=50, fmax=14000, power=2, mel_bins=64, top_db=80 (nfnet, effnet, convnext); (2) window_size=2048, hop_size=512, fmin=16, fmax=16386, power=2, mel_bins=256, top_db=80 (resnet). Sample rate and chunk length not stated (2021 2nd-place method).
- Model / backbone: 9 models: 4x eca_nfnet_l0, 2x tf_efficientnetv2_s_in21k, 2x resnet34, 1x convnext_tiny; "All backbones were pretrained on BirdCLEF2021 data".
- Head / pooling: BirdCLEF 2021 2nd-place method (not restated).
- Label handling: "union of the primary and secondary labels"; minority classes (N<20) cut by hand in Audacity into 10-30 s segments with noise reduction/reverb/gain effects, "5-20 additional sample files per target minority class".
- Loss: BCEWithLogitsLoss, weighted by rating.
- Augmentations: waveform: background noise (2020 nocall, 2021 nocall, freefield1010), GaussianNoise, PinkNoise, NoiseInjection, RandomVolume, TimeShift; image: SpecAug, CutOut, Lowpass, TranslateY. Parameters not stated.
- Training schedule: AdamW, LR=1e-3, weight decay=1e-5, cosine annealing with warmup; 25-30 epochs; validation "micro-f1@0.1 for scored_birds"; folds not stated.
- Pseudo-labelling: not stated.
- Inference: probability averaged over previous and next chunks; thresholds corrected with call/nocall binary classifier probabilities; per-class threshold = 90th percentile of test predictions.
- Reported effects: not stated.
- What did not work: SED ("could not make it past 0.72"), CoordConv, MC Dropout, Label Smoothing, undersampling majority classes, ViT / Swin.
- Compute: not stated.

#### 6. shinmura0 (https://www.kaggle.com/competitions/birdclef-2022/writeups/shinmura0-6th-place-solution-human-in-the-loop)
- Front end: input 5sec (train and inference); STFT resolution 250x254; window_size 1024, hop_size 630, mel_bins 250, fmin 50, fmax 14000. Sample rate not stated.
- Model / backbone: SED with eca_nfnet_l0, dm_nfnet_f0; pretrained source not stated.
- Head / pooling: "Only using "clipwise_output"".
- Label handling: human-in-the-loop: SED trained on primary label, high-confidence predictions verified by ear, "2,000 clean data" of scored birds (HIL_data, includes external Hawaiian data); other_data = ~130 non-scored species, initial 3 sec, primary label; psuedo_data = scored birds, initial 3 sec. Ratio HIL : other : pseudo = 1 : 4 : 1.
- Loss: BCEWithLogitsLoss; label smoothing alpha=0.1.
- Augmentations: time shift, pink and brown noise, ESC-50 mixing (frog, rain, airplane, crackling_fire), SpecAugment++ (mixing mel-spec with ESC-50).
- Training schedule: Adam lr=0.0001, CosineAnealing (T=10), Epoch 30.
- Pseudo-labelling: "psuedo_label = 0.25primay_label + 0.25x1st_generation_model + 0.5x2nd_generation_model".
- Inference: prediction_TA "prediction_now = now + 0.5next_5sec + 0.25next_10sec + 0.5previous_5sec + 0.25previous_10sec"; TTA over [t,t+5], [t-1,t+4], [t+1,t+6]; constant then per-species thresholds; ThreshD lowers threshold for 7 species (hawhaw, hawpet1, maupar, ercfra, crehon, puaioh, hawcre) if detected once in the minute, then re-predicts; ensemble: voting over 10 models (voting slightly better than average).
- Reported effects (Public / Private): not using 0.79 / 0.76; prediction_TA 0.78 / 0.75; + TTA 0.78 / 0.74; + ThreshO 0.82 / 0.77; + ThreshD 0.84 / 0.80. Overview: "public LB 0.79 -> 0.84".
- What did not work: AST, PCEN, ImportantAug, ArcFace, STFT Transformer, co-occurrence species maps, BirdClef2021 dataset.
- Compute: "Epoch:30 (about 14hours in Colaboratory)".

#### 7. Iafoss (https://www.kaggle.com/competitions/birdclef-2022/writeups/iafoss-7th-place-solution)
- Front end: Constant Q-transform, `CQT1992v2(sr=32000, fmin=256, n_bins=160, hop_length=250, output_format='Magnitude', norm=1, window='tukey', bins_per_octave=27)`, gradients disabled; log transform `x = (64*x + 1).log()`. Train on 5s chunks then 10-15s; inference on entire files.
- Model / backbone: semi-supervised pretrained ResNeXt50 and MiT-B2 (Segformer); conv collapsing to sequence (nemb=1024), Transformer layer.
- Head / pooling: AttHead (attention Conv1d + classification Conv1d, softmax over time), sequence and clip outputs.
- Label handling: unscored classes assigned to "unknown" (21+1 classes) in finetuning; global labels adjusted by PL when chunk has no call.
- Loss: Focal loss gamma=1 ("with a bug fix to accept smooth labels") plus segmentation loss from PL.
- Augmentations: MixUp on waves (label max, alpha 2); noise from Rainforest data, pink noise, signal weakening.
- Training schedule: (1) pretrain 2022+2021, generate PL; (2) retrain with heavy noise + segmentation loss; (3) freeze backbone, finetune on 2022, weighted sampling w~N^0.5, new PL; (4) as 3 with noise and segmentation loss. Each stage 32 epochs on 5s then a few epochs on 10-15s. LR, optimizer, folds not stated.
- Pseudo-labelling: PL from stage 1 and 3 used as segmentation targets.
- Inference: whole-file sequence output split into 5s chunks, class selected if max reaches threshold; `x = (torch.softmax(3*attn,-2)*torch.sigmoid(3*cla))` (softmax over class dimension); temperature rescaling; 2 models (MiT and ResNeXt50); "very low thresholds".
- Reported effects: single model "0.7971/0.7859" private/public; two models "0.7964/0.7936"; "more reasonable thresholds, capable of nocall separation" drop performance "by ~0.05"; transformer head "quite helps" (no numbers); ResNeXt50 vs MiT B2 "nearly the same".
- What did not work: not finished: ArcFace in attention head; metric learning and clustering for rare classes.
- Compute: not stated; first sub "5-6 days before the deadline".

#### 8. Kolya Forrat (https://www.kaggle.com/competitions/birdclef-2022/writeups/kolya-forrat-8th-place-solution-and-gold-on-last-a)
- Front end: step 1: mel with changed hop length, input shape [224, 512]; step 2: 15 s chunks (audio < 1 min) / 30 s chunks (> 1 min), ~40.000 records; step 3: AST-like Kaldi fbank (htk_compat, hanning window, frame_shift=9.7), normalized `(fbank - mean) / (std * 2)` with train mean/std; train on random 5 s crop, validate on first 5 s.
- Model / backbone: SED with tf_efficientnet_b0_ns (all steps).
- Head / pooling: SED (not detailed); dropout 0.4.
- Label handling: secondary labels 0.3, 0.4, 0.5 (step 3: 0.4); manual trimming of no-bird segments from scored audio, except skylar and houfin (70 records per class); step 3 up to 300 records per class per epoch.
- Loss: Focal BCE Loss.
- Augmentations: OneOf[AddGaussianNoise(0.001 to 0.011), NoiseInjection(0.04)] p=0.4; PitchShift(-4 to 4, p=0.1); Shift(-0.5 to 0.5, p=0.1); Gain(-12 to 12 dB, p=0.2); Normalize; FrequencyMasking(24), TimeMasking(96); step 3 mixup 0.4 for first 15 epochs, 0.07 for 16-22, none after.
- Training schedule: step 1: 30 epochs, LR 0.001, wd 0.0001, Adam betas (0.95, 0.999), CosineAnnealingLR; step 2: 60 epochs, LR 0.0013; step 3: 85 epochs, LR 0.0008. 7-fold CV with f1-macro, best checkpoints by thresholds 0.3 and 0.5.
- Pseudo-labelling: last 2 days: records filtered by 0.8 threshold, "Only ~15.000 left from ~40.000"; new model trained on all train data.
- Inference: multiply output by class weights (500 / count, clamp max 10; later power 0.25-0.75; step 3 clamp 8, power 0.6); mean-median averaging; "Max adder" (+threshold*0.5 if class max > threshold*2.5); ensembles across steps.
- Reported effects: step 1 class weights "0.77" public; secondary labels + ensembling "0.79"; step 2 + ensemble "0.81"; step 3 + ensemble "0.82" LB; PL model alone "0.79 LB"; final mean with best previous gave "0.79 private, when my previous best private was 0.78".
- What did not work: noise reduction, oversampling rare birds, trimming silence with noise reduction, weighted loss, 3-channel input; PaSST model, AST model, linear head models, PaSST preprocessing.
- Compute: not stated.

#### 9. FLY (https://www.kaggle.com/competitions/birdclef-2022/writeups/fly-9th-place-summary)
- Front end: SED: train first 5s, infer 5s; classifier: 7s random crop, infer 7s. Mel parameters not stated.
- Model / backbone: SED tf_efficientnet_b5_ns; melspectrogram classifier resnest50d_1s4x24d.
- Head / pooling: SED head (not detailed); classifier head not stated.
- Label handling: round 2 targets from OOF: primary 1.0 if oof > 0.5, 0.9975 if > 0.1, 0.5 if > 0.01, else 0.2; secondary 0.9975 if oof > 0.5, 0.8 if > 0.1, else 0.0025.
- Loss: not stated.
- Augmentations: SED: audio and melspec augmentation, mixup 2-3 samples, cutout; classifier: NoiseInjection(max_noise_level=0.04), PitchShift(max_range=3), RandomVolume(limit=4).
- Training schedule: two rounds (round 1 ensemble for OOF per 7s crop); epochs/LR not stated.
- Pseudo-labelling: OOF-modified targets (above).
- Inference: multiply the two models' probabilities, "set the top 33% highest confidence score in the test set as True".
- Reported effects: SED 0.76, classifier 0.77 private; ensemble 0.79.
- What did not work: weighted averaging "does not bring much improvement".
- Compute: not stated.

### Per-writeup technique blocks (rank > 10)

#### 11. Kakapoo (https://www.kaggle.com/competitions/birdclef-2022/writeups/kakapoo-11th-place-solution)
- Front end: A: window 1024, hop 320, sr 32000, fmin 50, fmax 14000, power 2, mel_bins 64, top_db None; B: window 1024, hop 512, sr 32000, fmin 16, fmax 16386, power 2, mel_bins 128, top_db 80.0.
- Model: 2021 2nd-place model via julian3833 notebook: seresnext26t_32x4d (A, B), eca_nfnet_l0 (A, B), seresnext50_32x4d (B); each "scored 0.81 on public".
- Augmentation: SpecAugment (time and frequency masking) "worked really well".
- Inference: top-K percentile threshold, 0.69 early (0.73-0.75 LB), ensemble 0.78 ("0.75" "even worked slightly better on the private"); shift +-1.5 s `p = 0.5*p0 + 0.25*pr + 0.25*pl`; boost a bird in all clips of a soundscape if 90-percentile confident elsewhere in it.
- What did not work: waveform augmentation, ff1010 background noise, clips with rating <= 2, balanced class weights, co-occurrence post-processing, YamNET bird/no-bird crop sampling.
- Not stated: head, loss, schedule, pseudo-labelling, compute.

#### 13. BirdsStandWithUkraine (https://www.kaggle.com/competitions/birdclef-2022/writeups/birdsstandwithukraine-few-words-about-14th-place-s)
- Front end: Librosa mel (nmels=128, defaults; 5s = 128x313) or PCEN; stationary denoising per file (per 5s chunk at inference); optional dropping of low-std time bins.
- Model: EfficientNet B0, B2, B3 (noisy-student weights), seresnet101 (mel multiclass); TensorFlow.
- Head / pooling: AutoPool over one axis then mean pooling.
- Label handling / loss: (1) multiclass 152 species, CategoricalCrossentropy label_smoothing=0.1 with sigmoid output, predictions divided by max; (2) multilabel on chosen species, weighted_cross_entropy_with_logits (weight=4.0, label_smoothing=0.1); ff1010bird tried as nocall class.
- Augmentation: random 5s crop, time stretch/compress, random padding, random low pass on mel, mix with ff1010bird no-bird records, mixing up to five consecutive 5s parts, Mixup beta=2, alpha=3*beta (lambda >= 0.5 for scored label).
- Validation metric: started with macro Fb, beta 16; then `M = (1/N) * (1/21) * ∑∑( (TP/(TP+FN) + TN/(TN+FP))/2 )` over scored classes.
- Inference: thresholds from validation, averaged and tuned by data amount; min 0.25 for 7 rare classes, skylar and houfin > 0.5; per-approach averaging then LB-selected weights; FP checks via std, file vs chunk mean/max, file-level max.
- External data: 2 Xeno-Canto Hawaii recordings, ff1010bird.
- Not stated: schedule, pseudo-labelling, numeric effects, what did not work, compute.

#### 15. furu (https://www.kaggle.com/competitions/birdclef-2022/writeups/furu-15th-place-summary)
- Front end: sr 32000, n_mels 128, fmin 20, fmax 16000, n_fft 32000//10, hop_len 3200//4, power 2, top_db 80; 5 sec and 7 sec chunks.
- Model: timm backbone (in_chans=1) + Linear head: eca_nfnet_l0, convnext_tiny, resnest50d.
- Label handling / schedule: secondary labels used; pretrain on 2020, 2021, 2022 data "without scored birds", then finetune on scored birds; a single model (head 30s train, tail 5s validation, 7s segment) plus 5-fold models (5s).
- Inference: TTA for 7s input: 0.25*pred1 + 0.5*pred2 + 0.25*pred3 over shifted windows (0:201, 40:241, 80:281); LB-weighted model averaging; voting re-weighting by per-model threshold exceedance "to grab more rare bird's TP"; percentile thresholds (2021 2nd).
- Not stated: augmentation, loss, pseudo-labelling, numeric effects, what did not work, compute.

#### 17. Ari + Enzo (https://www.kaggle.com/competitions/birdclef-2022/writeups/ari-enzo-simple-17th-place-solution-0-81-public-0-)
- Front end: 30 second clips split into 6 x 5 second parts; spectrogram resized to 256 x 512 with torchvision.
- Model: eca_nfnet_l0, eca_nfnet_l1, tf_efficientnetv2_m_in21k, seresnext50_32x4d, resnest50d_4s2x40d (2021 2nd-place pipeline via julian3833 notebooks).
- Label handling: primary and secondary labels as targets; background noise and label smoothing removed.
- Schedule: epochs 20 -> 25; Adam -> AdamW lr 1e-3, wd 1e-6; 5 folds per backbone; validation loss + public LB.
- Inference: 6 x 5 s snippets; average of all models (better than voting or voting+average).
- Reported effects: resize to 256 x 512 "a boost of 0.01 in public and private leaderboard"; eca_nfnet_l0 / l1 5-fold private 0.76 / 0.75.
- What did not work: PCEN, 2021 data, attention head, pink/gaussian noise augs, SED, window_size 1024 / hop_size 320, rating filters with label smoothing 0.01, more epochs.
- Compute: 2 A40 GPUs. Not stated: pseudo-labelling.

#### 19. pnq (https://www.kaggle.com/competitions/birdclef-2022/writeups/pnq-19th-place-solution-single-cnn-model)
- Front end: 128-dim melspec + normalization, 7 seconds.
- Model: single ResNeSt50 CNN, 5 folds StratifiedGroupKFold by author; ResNet nocall detector (pretraining, losses, artificial soundscapes only).
- Data / schedule: pretrain BirdCLEF2021 short audio + 2022; finetune 2022; model selection on OOF LRAP for scored birds, 2021 LB, and artificial soundscapes (scored birds mixed with 2021 nocalls).
- Loss: BCE; scored-bird weights x1.5; item weight x nocall-detector call probability; secondary weight 0.3; label smoothing; two auxiliary BCE heads (0.15 each) for family and order.
- Augmentation: ff1010 and 2021 soundscape background noise (pretraining only), MixUp, pink noise, bandpass noise, mixture-masking SpecAug.
- Inference: constant threshold; 6 underrepresented birds x2.0; neighbour-segment boost; nocall threshold.
- Reported effects: x2.0 rare birds "boosted my both public and private scores by 0.03"; neighbour boost "increased by ~0.02"; MixIT separation + classifier "0.75 on private lb".
- What did not work: MixIT, PASST and transformers, PANNs, finetune on 79 or 21 classes, per-soundscape quantile threshold, dynamic duration, daytime-specific models, nocall detector at submission.
- Not stated: pseudo-labelling, compute.

#### 23. bilzard (https://www.kaggle.com/competitions/birdclef-2022/writeups/bilzard-23th-place-solution)
- Front end: PANNs time window 20 seconds; other parameters not stated.
- Model: PANNs (2020 6th-place code, ResNet-34) x4 + PaSST (official implementation) x4.
- Head / pooling: ensemble aggregated by GeM pooling (p=3).
- Validation: all 131 unscored species trained; 21 scored split into 3 folds StratifiedGroupKFold by author.
- Loss: FocalLoss; PaSST KD `0.5 * (loss(pred, y) + loss(pred, y_pseudo_label))` from PANNs pseudo-labels.
- Augmentation: mixup + cutmix (PANNs), Gauss noise (PaSST).
- Schedule: AdamW; PANNs 40-100 epochs; PaSST 40 epochs.
- Inference: fixed-quantile thresholds per 4 species groups: top5, mid_top5, mid_low5, low6 = [0.100, 0.550, 0.350, 0.334] (tuned on public LB).
- Reported effects: late sub without PaSST "(0.7626->0.7645)", "PaSST have no positive effect".
- What did not work: soft balanced accuracy loss, binary classifier. Not stated: compute.

#### 34. sqrt4kaido (https://www.kaggle.com/competitions/birdclef-2022/writeups/sqrt4kaido-35th-experiment)
- Front end: regular melspectrogram best; PCEN and "linear spectrogram" (unbiased moving average) and per-channel frequency shifts "to no avail"; torchaudio vs librosa mel differ slightly.
- Model: PANNs-based SED with Linear layer replaced by LSTM ("slight improvement"); STFT Transformer and STFT Swin SED (Swin patch embedding) did not beat PANNs.
- Class imbalance: oversampling wavs of species with fewer than 20 wavs with strong augmentation only on them ("improved the score slightly"); CMO (oversampling minority at CutMix time) effective on mel; simple CutMix best.
- Loss: focal loss best; CBLoss, ASL, IBLoss no better (IBLoss raised CV, not Public).
- Validation: weighted TPR/TNR metric on 21 classes plus sample F1 on 152 classes; "could not correlate them with LB at all".
- Inference: per-class threshold linear in data count, 0.3 for most data to 0.05 for least; adding 0.2 to a class across the whole wav once found, restricted to 19 low-data species.
- What did not work: monophonic-sound detection, co-occurrence matrices, lat/long "outside Hawaii" model (about 0.6 public alone, no gain in combination), OOF pseudo labels adding/removing secondary labels.
- Not stated: backbone names, schedule, compute.

#### 43. Kinosuke (https://www.kaggle.com/competitions/birdclef-2022/writeups/kinosuke-44th-place-solution)
- Front end: 20sec training sections (40 sec tried, did not work).
- Model: hidehisaarai1213 BirdCLEF2021 SED starter, tf_efficientnet_b0_ns (tf_efficientnet_b3_ns tried); BCEFocal2WayLoss; 30 epochs; 5 folds.
- Label handling: MANY / FEW / VERY FEW species groups; "Few tripled and VERY FEW quadrupled"; secondary label added; "nocall" as 153rd class from ff1010bird-duration10.
- Augmentation: strong (p=0.5) for FEW and weak (p=0.2) for MANY: AddGaussianNoise(0.001 to 0.015), AddGaussianSNR, Gain(-12 to 12), TimeStretch(0.8 to 1.25), AddBackgroundNoise(3 to 30 dB), AddShortNoises, PitchShift(-4 to 4), Shift(-0.5 to 0.5).
- Inference: threshold 0.02; final sub mixed all folds equally.
- Reported effects (public / private, fold0): baseline 0.6406 / 0.6843; + oversampling 0.7025 / 0.6916; + second label 0.7053 / 0.6871; + nocall class 0.7572 / 0.7473; fold0+fold2 weighted 0.7730 / 0.7600 (not selected, judged public overfit).
- What did not work (on public): FEW 4x / VERY FEW 7x, 40 sec sources, b3 backbone (used in ensemble).
- Not stated: pseudo-labelling, compute.

#### 50. Node (https://www.kaggle.com/competitions/birdclef-2022/writeups/node-50th-place-solution)
- Front end: 20-second segmented mel-spectrogram.
- Model: ResNet101d (model1, Normalize + PinkNoise) and ResNeXt50d_32x4d (model2, Normalize + GaussianNoise + RandomVolume); GeM pooling over frequency and time, fc to 152 outputs.
- Loss / optimizer: Focal loss based on BCEWithLogitsLoss; SAM optimizer based on Adam.
- Augmentation: noise as above; MixUp p 0.25.
- Inference: logical OR / product of thresholded predictions; thresholds tuned on public score.
- Reported effects: PANNs model CV 0.789 / Public 0.739 / Private 0.711 -> new model CV 0.805 / 0.7634 / 0.7210; SAM "improved by about 0.02" public (SED model); OR ensemble of 0.7176 and 0.7008 -> 0.7292 private; noise augs lowered CV but raised Public.
- What did not work: Swin Transformer backbones, PaSST, multi-head attention on features, pseudo label.
- Not stated: schedule, compute.

#### 65. Enemy PIDGEY used SAND-ATTACK (https://www.kaggle.com/competitions/birdclef-2022/writeups/enemy-pidgey-used-sand-attack-65th-place-writeup-b)
- Front end: seresnext trained on first 5 seconds; effnet on seconds 5 to 10 (if > 10 s) else first 5.
- Model: SED ensemble, seresnext26tn_32x4d and tf_efficientnet_b0_ns (timm), 5 folds each, 30 epochs, different seeds.
- Labels / loss: primary + secondary labels; focal loss alpha = 0.75, gamma = 5 ("a huge boost", good CV/LB correlation).
- Augmentation: audio and image augmentations, Cutmix and mixup (parameters not stated).
- Schedule: CosineAnnealingLR Tmax=7 (seresnext), Tmax=4 (effnet).
- Inference: ensemble threshold 0.25.
- What did not work: noise reduction, PCEN, GeM, AdamW, OOF pseudo labels, reducing/selecting dataset samples.
- Compute: Google Colab. Not stated: numeric effects.

#### 70. Lovely Bird (https://www.kaggle.com/competitions/birdclef-2022/writeups/lovely-bird-70th-place-solution)
- Front end / training: 5 second training clips; PCEN used (effect unknown).
- Augmentation: mix two audio into one; Gaussian and pink noise.
- Inference: cut input into 4 pieces and average; percentage-based threshold (2021 2nd place).
- Uncertain: AdamW, sample equalization. Did not work: focal loss ("Both CV and LB have dropped").
- Reported: final CV 0.82, public 0.77, private 0.7124.
- Compute: "my 3080ti". Not stated: model/backbone, loss, schedule, pseudo-labelling.

#### 571. thacrobatheskis (https://www.kaggle.com/competitions/birdclef-2022/writeups/thacrobatheskis-571st-place-solution)
- Front end: log magnitude spectrograms, linear frequency bins 1-10 kHz, 128x256 per 5 seconds.
- Model: from-scratch "DumbBirdClassifier": four Conv1d (kernel 4, stride 2, 128 channels) over time, max pooling over time, two Linear layers, Sigmoid.
- Augmentation: SpecAugment-style random frequency and time masking.
- Training: random 80/20 split, score per dschettler8845's metric description; all models overfit.
- Inference: threshold 0.5 -> 0.3 gave 0.51 -> 0.57, nothing beyond.
- What did not work: 30 sec training clips vs 5 sec, Wav2Vec 2.0 feature extractor, pretrain 152 then finetune 21, loss reweighting / focal loss (oversampling "seemed to perform the best").
- Not stated: loss (BCE implied by focal comparison, UNVERIFIED), compute.

#### extra. syamoji141chan, "A Journey of Hand Labeling" (https://www.kaggle.com/competitions/birdclef-2022/discussion/327065)
- Label handling: hand-labelled primary label and secondary labels "with three birds singing every 5 seconds"; dataset https://www.kaggle.com/datasets/syamoji141chan/birdclef2022-handlabel; labelling notebook shows spectrograms and audio.
- Not stated: front end, model, loss, augmentation, training, inference, effects, compute (author is on team furu, 15th, per API members).

#### extra. jingwora1, "Solution & Code Summary (Gold)" (https://www.kaggle.com/competitions/birdclef-2022/discussion/327744)
- Content: table of ranks 1 to 11 with private scores, writeup links, code link for 2nd (BirdNET inference notebook) and GitHub link for 4th (https://github.com/vlomme/Birdcall-Identification-compet).
- Not stated: any technique detail beyond the links.

#### extra. Kaggle host recap, "Leaderboard Finalized - Congratulations to the Winners; Recap" (https://www.kaggle.com/competitions/birdclef-2022/discussion/327565)
- No technical content. Facts: "1,019 participants making a submission on 807 teams", "23,352 submissions from 62 countries", "The winning submission was made in the final 16 hours!"; leaderboard cleaned of rule-violating teams. Index of solution posts (1st to 9th, 11th, 13th, 15th, 17th, 19th, 23rd, 43rd, 50th place).
- Not stated: any technique detail.

#### extra. stefankahl (host), "Best working note award. Announcing winners." (https://www.kaggle.com/competitions/birdclef-2022/discussion/333581)
- No technical content. Five teams submitted CLEF working notes; the two awarded ($2,500 GCP credits each) were Conde & Choi, "Few-shot Long-Tailed Bird Audio Recognition" (team "Golden birds", https://arxiv.org/abs/2206.11260) and Miyaguchi et al., "Motif Mining and Unsupervised Representation Learning for BirdCLEF 2022" (team "DS@GT"). The other three: Sampathkumar & Kowerko (team "Arunodhayan"), Martynov & Uematsu (team "UEMU & slime"), Krishnan, Khandelwal & Garg. Techniques of these papers: see the CLEF 2022 working notes subsection.


Blocks / writeups found: 25 / 25. Rank 10 (yuvaramsingh) has no writeup, so it has no block.

### Repos, papers and external links
- KDL (1st): GitHub https://github.com/Selimonder/birdclef-2022 (README: reproduce via `5folds.sh`, background noise from christofhenkel's birdclef2021-background-noise dataset, manually chunked `maupar` dataset realsleim/maupar-fix; credits selimsef/xview3_solution and ChristofHenkel 2021 2nd-place and landmark-2021 repos); inference kernel https://www.kaggle.com/code/ivanpan/fork-of-fork-of-cls-exp-1-870246-021187-967146/notebook?scriptVersionId=96433080; tattaka 2021 SED https://www.kaggle.com/competitions/birdclef-2021/discussion/243293; ilu000 SETI stride trick https://www.kaggle.com/competitions/seti-breakthrough-listen/discussion/266385; ESC-50 https://www.kaggle.com/datasets/mmoreaux/environmental-sound-classification-50.
- LeonShangguan (2nd): BirdNET https://birdnet.cornell.edu/ ; https://github.com/kahst/BirdNET-Analyzer ; labels file https://github.com/kahst/BirdNET-Analyzer/blob/main/checkpoints/V2.1/BirdNET_GLOBAL_2K_V2.1_Labels.txt ; licence issue https://github.com/kahst/BirdNET-Analyzer/issues/40 ; Meet the host https://www.kaggle.com/competitions/birdclef-2022/discussion/307941 ; modified repo dataset https://www.kaggle.com/datasets/leonshangguan/birdnet. ; BirdNET inference https://www.kaggle.com/code/leonshangguan/birdnet-inference ; own models https://www.kaggle.com/code/leonshangguan/private-7-8-final-of-submission ; kaerunantoka notebook https://www.kaggle.com/code/kaerunantoka/birdclef2022-use-2nd-label-f0.
- UEMU & slime (3rd): CNN repo https://github.com/dazzle-me/birdclef-2022-3rd-place-solution ; inference https://www.kaggle.com/code/asaliquid1011/birdclef2022-3rd-place-inference ; kaerururu notebook https://www.kaggle.com/code/kaerunantoka/birdclef2022-ex005-f0-infer ; BirdCLEF 2021 2nd place https://www.kaggle.com/competitions/birdclef-2021/discussion/243463 ; vlomme 2021 https://www.kaggle.com/competitions/birdclef-2021/discussion/243351 ; rainforest 2nd https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220760 ; paper https://ceur-ws.org/Vol-3180/paper-170.pdf.
- =( (4th): 2020 https://www.kaggle.com/competitions/birdsong-recognition/discussion/183269 ; 2021 https://www.kaggle.com/competitions/birdclef-2021/discussion/243351 ; GitHub https://github.com/vlomme/Birdcall-Identification-compet (from summary thread 327744).
- Common Kestrel (5th): julian3833 baseline https://www.kaggle.com/code/julian3833/birdclef-21-2nd-place-model-submit-0-66 and train notebook (rating-weighted loss); call/nocall classifier config https://github.com/ChristofHenkel/kaggle-birdclef2021-2nd-place/blob/main/configs/pp_binary_ext3_1.py ; Audacity.
- shinmura0 (6th): HIL method https://www.kaggle.com/competitions/happy-whale-and-dolphin/discussion/319813 ; 2021 annotations https://www.kaggle.com/competitions/birdclef-2021/discussion/239911 ; external Hawaiian data https://www.kaggle.com/code/amandanavine/hawaiian-bird-species ; augmentation notebook https://www.kaggle.com/code/shinmurashinmura/birdclef2022-basic-augmentation/notebook ; SpecAugment++ https://www.kaggle.com/competitions/birdclef-2022/discussion/307880 ; threshold post https://www.kaggle.com/competitions/birdclef-2022/discussion/318999.
- Iafoss (7th): BirdCLEF 2021 paper http://ceur-ws.org/Vol-2936/paper-141.pdf ; https://github.com/facebookresearch/semi-supervised-ImageNet1K-models ; https://github.com/NVlabs/SegFormer ; Rainforest data https://www.kaggle.com/c/rfcx-species-audio-detection/data.
- Kakapoo (11th): SpecAugment https://arxiv.org/abs/1904.08779 ; iafoss shift trick https://www.kaggle.com/competitions/birdclef-2021/discussion/243343.
- Ari + Enzo (17th): https://www.kaggle.com/code/vexxingbanana/18th-place-solution-0-77-private-0-81-public.
- pnq (19th): MixIT https://arxiv.org/pdf/2110.03209.pdf , https://bird-mixit.github.io ; mixture masking https://arxiv.org/pdf/2103.16858v3.pdf ; PaSST https://arxiv.org/abs/2110.05069 ; 2021 1st place https://www.kaggle.com/c/birdclef-2021/discussion/243304.
- bilzard (23rd): https://github.com/kkoutini/PaSST ; author-grouped CV notebook https://www.kaggle.com/code/tatamikenn/birdclef22-meta-sub-clip-60sec-group-by-author/notebook.
- sqrt4kaido (34th): Japanese blog https://sqrt4kaido.hatenablog.com/entry/2022/05/29/034449 ; https://github.com/jfpuget/STFT_Transformer ; Swin SED https://arxiv.org/abs/2202.00874 ; CMO https://arxiv.org/abs/2112.00412 ; ASL https://arxiv.org/abs/2009.14119.
- Node (50th): SAM https://github.com/davda54/sam ; PaSST.
- Enemy PIDGEY (65th): focal loss https://arxiv.org/pdf/1708.02002.pdf ; GeM https://arxiv.org/abs/1711.02512 ; metric explainer https://www.kaggle.com/competitions/birdclef-2022/discussion/314999.
- syamoji141chan (furu): hand-label dataset https://www.kaggle.com/datasets/syamoji141chan/birdclef2022-handlabel and notebook https://www.kaggle.com/code/syamoji141chan/birdclef2022-handlabelingnotebook/notebook.
- Working-note award winners preprint: Conde & Choi https://arxiv.org/abs/2206.11260 (forum 333581).

### CLEF 2022 working notes

**(a) Overview paper.** S. Kahl, A. Navine, T. Denton, H. Klinck, P. Hart, H. Glotin, H. Goëau, W.-P. Vellinga, R. Planqué, A. Joly, "Overview of BirdCLEF 2022: Endangered bird species recognition in soundscape recordings", https://ceur-ws.org/Vol-3180/paper-154.pdf
- Dataset: train "more than 14,800 recordings covering 152 species" from Xeno-canto, with recording-site location info; test 5,356 one-minute soundscapes (~90 h) from LOHE, 7 sites on 3 islands, SM2/SM4 recorders, annotated in Raven Pro; "a total of 21 scored bird species, 15 species endemic to the Hawaiian Islands and 6 introduced species".
- Evaluation: weighted macro-F1 variant; weights equalise positives vs negatives within each species and total weight across species; "strongly emphasizes recall over precision". Ranking metrics of earlier editions were replaced because real deployments need thresholds.
- Baseline: all-False = 0.5112 private (0.4849 public); 665 teams beat it. Best: 0.8527 private ("public 0.9128"); top 10 within 7%. Note: paper-161 Table 1 gives 1st place public 0.8953 and 2nd place public 0.9128, and the API has KDL at public rank 2, so the overview's "public 0.9128" likely belongs to the 2nd-place run (UNVERIFIED).
- Top-team summary: "Most approaches were based on convolutional neural network ensembles"; few-shot learning "vastly underrepresented"; percentile-based thresholding from 2021 was the most notable post-processing; focal loss most notable loss; audio transformers gave inconsistent results.
- Per-species analysis (top 5 submissions): average co-firing rate 9.3% across species pairs; 'I'iwi / 'Apapane co-firing 68%; 95th percentile 31.6%, all within a cluster of nine honeycreepers and thrushes. About one third of test segments had a target species, but top-5 submissions labelled at least one species in 94% of segments, so pairing with "an upstream binary bird detector" is suggested. Only a weak correlation between training-sample count and per-species performance.
- It says "eight teams also submitted full working notes" but summarises five (the five listed in forum 333581); BirdNET use by top teams is not discussed.

**(b) Team papers.**
- paper-161: M. V. Conde, U.-J. Choi, "Few-shot Long-Tailed Bird Audio Recognition", https://ceur-ws.org/Vol-3180/paper-161.pdf. Rank: self-reported "18th place of 807 teams" (team "Golden birds" per forum 333581; Kaggle team name not in our top-15 data, so API rank UNVERIFIED). Best working note award winner. Code https://github.com/Choiuijin1125/bclef2022.
  - 2021 2nd-place style 6 x 5 s mel input (32 kHz, 128 mels, 50 to 14000 Hz, hop 512); 9 backbones / 22 models, SED heads; tf_efficientnet_b0_ns best (CV 0.8745, 0.7817 public / 0.7548 private with class-wise thresholds).
  - "selective mixup" of the 21 scored birds into every batch ("boosted + 0.03"); background noise from freefield1010, BirdVox-DCASE-20k, 2021 train_soundscapes; focal BCE, rating-weighted loss, one-sided label smoothing 0.01.
  - Post-processing: "Penalization" subtracting 0.8 x class frequency share (ensemble 0.8359 public / 0.7630 private) vs class-wise quantile thresholds tuned for nocall AUC on 2021 train_soundscapes (ensemble 0.7971 / 0.7733).
- paper-168: S. Krishnan, P. Khandelwal, R. Garg (Stanford), "Bird Species Classification: One Step at a Time", https://ceur-ws.org/Vol-3180/paper-168.pdf. Kaggle rank: not stated in the paper (UNVERIFIED).
  - Frames species ID as sequential taxonomy prediction (order, family, ..., species) with an LSTM over mel-spectrogram features.
  - Logit shifting from each rank's prediction to the next rank.
  - 70% test accuracy vs 0.57 for an MLP baseline on a 60/20/20 train/test/validation split of 14850 training samples (not a leaderboard score).
- paper-170: E. Martynov, Y. Uematsu, "Dealing with Class Imbalance in Bird Sound Classification", https://ceur-ws.org/Vol-3180/paper-170.pdf. Kaggle rank: 3rd, team UEMU & slime (names match API members martynoveduard, asaliquid1011; paper says "third place on private leaderboard").
  - CNN (2021 2nd place, BCE) + PANN-style SED trained in two stages with OOF pseudo-labels (BCE or focal).
  - Hand labelling of small classes (4-5 hours) and oversampling to 10 samples.
  - Bird split with per-group thresholds (91st percentile for rare birds, 0.05 for others, skylar 0.35); lowering 0.05 to 0.03 reaches 0.8274 private.
- paper-171: A. Miyaguchi, J. Yu, B. Cheungvivatpant, D. Dudley, A. Swain (Georgia Tech, team "DS@GT"), "Motif Mining and Unsupervised Representation Learning for BirdCLEF 2022", https://ceur-ws.org/Vol-3180/paper-171.pdf. Kaggle rank: not stated; best public LB 0.48 (below the 0.4849 all-False public baseline). Best working note award winner. Code github.com/acmiyaguchi/birdclef-2022.
  - Matrix profile / motif mining (SiMPle-fast) over spectrograms to find repeated call segments.
  - Tile2Vec-style embedding trained with triplet loss on motif windows.
  - MLP and decision-tree classifiers on embeddings; authors call performance "still poor".
- paper-174: A. Sampathkumar, D. Kowerko (TU Chemnitz, team "Arunodhayan"), "TUC Media Computing at BirdCLEF 2022: Strategies in identifying bird sounds in a complex acoustic environments", https://ceur-ws.org/Vol-3180/paper-174.pdf. Rank: self-reported "69th rank among 807 teams", private 0.7126 (API rank UNVERIFIED; our data only has top 15 plus writeup ranks, and 70th place Lovely Bird is 0.7124, consistent).
  - Systematic ablation of 8 waveform/spectrogram augmentations; best combo (tanh distortion, mixup of random species, Gaussian noise, denoise, loudness normalisation) raised F1 0.55 to 0.67 on SED-DenseNet-121.
  - Mel 32 kHz, 224 mels, 0 to 16000 Hz, n_fft 2048, hop 512; validation folds mixed with pink noise (CV-BG) to mimic the test domain.
  - SED-EfficientNet-b0-ns best single (0.74 public / 0.69 private); 5-model bagging 0.75 / 0.71.

