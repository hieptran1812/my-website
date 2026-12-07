# Kaggle Audio and Speech: Writeup Bank, Part 1 (2013 to 2019)

Built 2026-12-08 for `.claude/plans/kaggle-audio-speech-series.md` (Wave 0). Scope: the 2013 whale and bird competitions, the two 2017 Text Normalization competitions, TensorFlow Speech Recognition, and Freesound Audio Tagging 2018 and 2019.

## How this bank was verified (read first)

- **Primary source = Kaggle's own JSON endpoints**, called through `.claude/scripts/kaggle-api.sh` (same recipe as `kaggle-rl-writeup-bank-part1.md`):
  - `competitions.CompetitionService/GetCompetition` (dates, `totalTeams`, `reward`, daily and final submission limits, metric name, max team size)
  - `competitions.PageService/ListPages` (Evaluation, Data, Rules, Prizes, Timeline, Kernels Requirements pages; quoted below)
  - `competitions.LeaderboardService/GetLeaderboard` (final private LB: rank, private score, team, members, public rank; and the `solutionWriteUpUrl` each team linked)
  - `discussions.DiscussionsService/GetTopicListByForumId` (`sortBy:"TOP"`, all pages; every topic of every forum listed, then filtered by title and by author rank) and `GetForumTopicById` (`includeComments:true`) for the full text of each writeup and of every comment by a top-10 author.
- Every rank, team, score and public rank in the top-10 tables comes from the **final private leaderboard API**. Every technical claim comes from the **team's own text**: a Kaggle post or comment, its linked GitHub README, or its own technical report / working note (DCASE 2018 and 2019 technical reports, NIPS4B 2013 proceedings). Quotes are verbatim; paraphrases are marked as such by not being in quotes.
- **"Writeups found"** counts every team that published a description of its own method anywhere I could reach (Kaggle topic, Kaggle comment, GitHub README, technical report, blog). A bare code dump with no description is listed but flagged "code only".
- Several 2013 and 2017 writeups were posted as **comments inside a shared thread**, not as their own topic. Their URL is the thread plus the comment id (`#<id>`).
- Kaggle's `writeups/<slug>` URLs are the migrated form of the forum topics; both are given where the API returned both.
- **UNVERIFIED** marks anything I could not confirm from a primary source. "not stated" in a decision log means the writeup does not say it.
- No em dashes in this file by house rule. Public LB = public leaderboard; private LB = final standing.

### Competitions in this part

| Slug | API title | Enabled → API deadline | Teams (API) | Prize (API) | Metric (API) |
|---|---|---|---|---|---|
| `whale-detection-challenge` | The Marinexplore and Cornell University Whale Detection Challenge | 2013-02-08 → 2013-04-08 | 245 | $10,000 | AUC |
| `the-icml-2013-whale-challenge-right-whale-redux` | ICML 2013 Whale Challenge, Right Whale Redux | 2013-05-10 → 2013-06-17 | 129 | $500 | AUC |
| `mlsp-2013-birds` | MLSP 2013 Bird Classification Challenge | 2013-06-17 → 2013-08-19 | 79 | $1,800 | AUC |
| `multilabel-bird-species-classification-nips2013` | Multi-label Bird Species Classification, NIPS 2013 | 2013-10-16 → 2013-11-24 | 32 | Knowledge | AUC |
| `text-normalization-challenge-english-language` | Text Normalization Challenge, English | 2017-09-05 → 2017-11-20 | 260 | $25,000 | Categorization Accuracy |
| `text-normalization-challenge-russian-language` | Text Normalization Challenge, Russian | 2017-09-05 → 2017-11-20 | 162 | $25,000 | Categorization Accuracy |
| `tensorflow-speech-recognition-challenge` | TensorFlow Speech Recognition Challenge | 2017-11-15 → 2018-01-16 | 1,313 | $25,000 | Categorization Accuracy |
| `freesound-audio-tagging` | Freesound General-Purpose Audio Tagging Challenge | 2018-03-29 → 2018-08-01 | 556 | Knowledge | MAP@{K} (K=3) |
| `freesound-audio-tagging-2019` | Freesound Audio Tagging 2019 | 2019-04-04 → 2019-06-17 | 880 | $5,000 | Weighted Label Ranking Average Precision |

---

## whale-detection-challenge (Marinexplore and Cornell Whale Detection, 2013)

### Facts
- **Dates:** enabled 2013-02-08, deadline 2013-04-08 (extended; host topic 3947 "New Deadline - April 8, 2013"). Host segment 1 (Featured).
- **Teams:** 245 (API `totalTeams`; the private LB array has 247 rows). 309 competitors, 3,293 submissions.
- **Prize:** $10,000: "First place $8,000, Second place $2,000" (Prizes page). Winners must "provide code, as well as description of their algorithm in document form" and grant Marinexplore and Cornell a licence (Rules).
- **Metric:** area under the ROC curve over 54,503 test clips; "Submissions should be a real-valued column of size 54503 x 1 and in the same order of the clips in the test set" (Evaluation).
- **Data:** "30,000 training samples and 54,503 testing samples. Each candidate is a 2-second .aiff sound clip with a sample rate of 2 kHz." Label 1 = contains a North Atlantic right whale up-call (Data page).
- **Limits:** 4 entries per day, up to 5 final submissions (API `maxDailySubmissions` 4, `numScoredSubmissions` 5; the Rules page carries two template blocks, one saying 2 per day; the API value is the operative one, UNVERIFIED which applied on day 1). Public LB = 30% of test (API `leaderboardPercentage`). No team-size limit. No compute limit (file-upload competition).
- **Data-ordering leak (documented, not a rules breach):** Christopher Hefele, topic 4078 (2013-03-22): "the audio files are not randomly ordered & numbered ... If you plot a simple 1000-pt moving average of the labels ... It shows significant stretches of files that have either many or few upcalls ... it looks like the same sort of ordering exists in the test set, too." The host summary (topic 4472) confirms both winners used it: "even the temporal ordering of labeling (positive or negative) ... This temporal clustering feature in this dataset might not be something reliable that we could use in our updated automated detection system."

### Final private LB top 10

| Rank | Team | Members | Private AUC | Public rank (score) |
|---|---|---|---|---|
| 1 | SluiceBox | Scott Dobson, Nick Kridler | 0.98384 | 1 (0.98410) |
| 2 | alfnie | Alfonso Nieto-Castanon | 0.98378 | 2 (0.98393) |
| 3 | RBM | Charlie Tang, Navdeep Jaitly, ShallowNet | 0.98226 | 4 (0.98101) |
| 4 | Free Willzyx | Brian Cheung, ejhumphrey | 0.98210 | 3 (0.98172) |
| 5 | Jure Zbontar | Jure Zbontar | 0.98079 | 5 (0.98066) |
| 6 | Daniel Nouri | Daniel Nouri | 0.98070 | 6 (0.98060) |
| 7 | Tree growers | Gilles Louppe, Peter Prettenhofer | 0.97982 | 8 (0.97951) |
| 8 | sedielem | sedielem (Sander Dieleman) | 0.97974 | 7 (0.97975) |
| 9 | Paul Horsfall | Paul Horsfall | 0.97712 | 10 (0.97668) |
| 10 | megasoft | chausler, thomas rost, jansoe | 0.97683 | 9 (0.97707) |

No team linked a `solutionWriteUpUrl`. All writeups are comments in topic 4156 "Features & classification approaches" (`/competitions/whale-detection-challenge/discussion/4156`).

### All published writeups (7 writeups found, plus the host summary)

| Rank | Team | URL | Key idea |
|---|---|---|---|
| 1 | SluiceBox | discussion/4156#21933, #22410; code github.com/nmkridler/moby | Binary-mask template matching (OpenCV `matchTemplate`) on contrast-enhanced spectrograms + per-slice statistics, sklearn GradientBoostingClassifier, plus a file-ordering feature |
| 2 | alfnie | discussion/4156#22461 | Formant tracking of the 0 to 400 Hz up-sweep, sweep descriptors, gradient-boosted RF, linear post-processing, then temporal order |
| 5 | Jure Zbontar | discussion/4156#22491 | CNN on spectrograms; random 1.7 s crops and "add a no-call spectrogram" augmentation; 16-seed ensemble |
| 6 | Daniel Nouri | discussion/4156#22482, #22492; blog danielnouri.org "Using deep learning to listen for whales" (2014-01-10) | Five-hidden-layer CNN on spectrograms, random-patch augmentation, no ordering information |
| 7 | Tree growers | discussion/4156#22415; code github.com/glouppe/whale-challenge | ~13,000 PLP/MFCC statistics, RF feature selection to 2,000, stacked tree ensembles + ordering |
| 8 | sedielem | discussion/4156#22382, #22433; code github.com/benanne/kaggle-whales | Spherical k-means features on whitened spectrogram patches, max-pooled, random forests |
| 9 | Paul Horsfall | discussion/4156#22408 | RBM-learned features on whitened spectrogram patches, conv + pooling, small FC head, 2-net average |
| (host) | Cornell BRP via Marinexplore | discussion/4472 "Summary of the Competition" | Both winners built a frequency-time "tight box" around the call; 1st used template matching, 2nd a Viterbi up-sweep tracker; ranks 3, 4, 6 used convnets |

Not found: rank 3 RBM (Tang, Jaitly), rank 4 Free Willzyx, rank 10 megasoft. Searched the forum (all 35 topics) and the web; no writeup. The host summary says ranks 3 and 4 used "a deep learning approach (in particular, a convolutional network)" (UNVERIFIED beyond that sentence).

### Decision log, rank 1: SluiceBox (Nick Kridler, Scott Dobson)
Sources: comments #21933 (mid-competition) and #22410 (post-deadline) in topic 4156; README of github.com/nmkridler/moby.

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | Standard audio features did not work | "I didn't have much luck with the typical audio features (mfcc's, rolloff, etc.)." |
| Hypothesis | Few distinct call shapes, so a handful of templates can cover them | "Fortunately, there aren't many unique right whale calls, so I've been able to get away with a handful of templates." |
| Experiment | Error-driven feature building | "Most of my progress has been from looking at missed detections (low probability ~0.2 or less) and then trying to create metrics to address them." |
| Experiment | Contrast enhancement, two demeaned images | "The biggest gain came from trying to enhance the contrast in the images ... I had better results if I did the template matching on two images: one with the demeaned in the frequency dimension and one demeaned in the temporal dimension." |
| Evidence (CV) | Local CV tracks LB | "If I do 10-fold cross validation, it matches up pretty well to my leaderboard score. I'm lazy, so I typically use 2 folds while I'm developing." |
| Evidence (LB) | Audio-only model | "I used around 25 templates in total ... Throwing all of that into sklearn's GradientBoostingClassifier yielded ~0.981." |
| Decision | Add the file-ordering feature | "When I incorporated the ordering information, I got a huge boost pushing it to 0.9838. The feature I derived from the ordering was just a simple sliding mean with the center removed." |
| Decision | Average two ordering windows | "if I used 64 bins and 128 bins, I got similar results, but they were a little uncorrelated, so I took the average and it boosted the score a little more." |

Compute: not stated. Pipeline order from README: `genTrainMetrics.py`, `genTestMetrics.py`, `ordering.py`, `submission.py` (Python, NumPy/SciPy, pandas, OpenCV, scikit-learn).

### Decision log, rank 2: alfnie (Alfonso Nieto-Castanon)
Source: comment #22461 in topic 4156. Short; most steps not stated.

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | not stated | |
| Hypothesis | An up-call is a frequency up-sweep that can be tracked | "I used initially a formant tracking algorithm to detect a possible frequency up-sweep in the 0-400Hz range, and generated from this a set of sound descriptors (e.g. frequency trajectory and velocity, average and variability in the frequency spectrum during the estimated sweep portion of the sound, normalized spectrum to capture possible harmonic structure, etc.)." |
| Experiment | GB-RF plus a fitted linear post-processing | "Then I used a standard gradient boosted RF for classification, followed by a simple linear post-processing (the linear combination + 1st order interaction of prediction average and prediction 'confidence' that maximized the resulting AUC measure)." |
| Evidence | Audio-only vs with ordering | "Performance using only this information was around 0.976. The rest, up to 0.984, was gained by adding temporal-order information to the predictions." |
| Decision | Add temporal order (as above) | same sentence |

The host summary adds that the 2nd-place method "used a Viterbi algorithm to find the exact trajectories of frequency up-sweeps" (host wording, not the team's).

### Decision log, rank 3: RBM (Charlie Tang, Navdeep Jaitly)
No writeup found. Every row: not stated. Do not describe their method beyond the host's "convolutional network" sentence, and label even that as the host's description.

### Other top-10 writeups

- **Rank 5, Jure Zbontar.** Model: CNN, "15 and 30 convolutional maps with kernels of size 7 x 7", max-pool 2x2, FC 200, single logistic output, ReLU, dropout 0.2 input / 0.5 FC. Front end: spectrogram. Augmentation: "a random 1.7 second long clip" and "x_new = x_orig + 0.28 * x_nocall" (adding a no-call training spectrogram). Labels: no ordering, "I shuffled the examples before training". Inference: max over first, middle, last 1.7 s; "combining 16 neural nets, each one initialized with a different random seed" for 0.98067; single net 0.9795 public. Did not work: "I tried scaling the spectrogram ... it didn't"; "Using momentum, weight-decay or rmsprop did not help much". Compute: "Training one network on a CPU took about 4-6 hours."
- **Rank 6, Daniel Nouri.** Model: convnet, "My best single net reached an AUC of 0.978. It used five hidden layers. Averaging over models gave me 0.981." Front end: spectrogram only (best input 205x160). Augmentation: random patches with a sliding window. Labels: "I did not use any temporal order information." Did not work / not tried: pre-training on test data "didn't get to". Hyperparameter spread: "the resulting AUCs varied between 0.968 and 0.978." Compute: blog says GPU implementation "700x faster than real-time" on "a single NVIDIA GTX 580".
- **Rank 7, Tree growers (Louppe, Prettenhofer).** Front end: "PLP spectra, PLP cepstra and MFCC features at several sampling rates", plus max/min/mean/var, "roughly 13000 features", RF-importance selection to "the 2000 best predictors". Model: GBC best single "around 0.973~", ensembles of GBC, then stacking with a GBC, plus ordering in the stacker. Did not work: DBNs, "a hard time getting over 0.96" (Prettenhofer, quoted in #22492). Compute: not stated.
- **Rank 8, sedielem.** "k-means to learn features on whitened patches extracted convolutionally from contrast-normalised spectrograms, then max-pooled ... random forests seemed to work best". Random search over spectrogram size, patch size, normalisation; averaged a few best models. Compute: "fairly fast".
- **Rank 9, Paul Horsfall.** "learned features on patches of whitened spectrogram with an RBM, then convolution/pooling, with a couple of small fully connected layers on top"; averaged best two nets. Nothing else stated.

### Per-writeup technique blocks (every writeup, from each team's own text)

*whale group source note:* Sources read: t4156.md + raw4156.json (full comment text, topic 4156), f4156.txt, t4472.md (host summary), gh/nmkridler_moby.md, t4871.md + raw4871.json (full comment text, topic 4871), t4865.md, gh/nmkridler_moby2.md. Code read (curl from raw.githubusercontent.com, saved in web/moby/ and web/moby2/): moby `metrics.py`, `fileio.py`, `genTrainMetrics.py`, `classifier.py`, `ordering.py`, `submission.py`, `templateManager.py`, `templateReduced.csv`; moby2 `metrics.py`, `fileio.py`, `genTrainMetrics.py`, `classifier.py`, `driver.py`, `templateManager.py`, `templateBase.csv`, `manyMoreTemplates.csv`. Nouri blog read via web.archive.org snapshot of danielnouri.org/notes/2014/01/10/using-deep-learning-to-listen-for-whales/ (saved web/nouri/blog.html). Not read: github.com/glouppe/whale-challenge, github.com/benanne/kaggle-whales.
Values tagged "(code)" come from the released repo, not from the forum post. Values tagged "(derived)" are arithmetic on stated/code parameters, not stated by the author.

Context (Data page, host summary): 2 s .aiff clips at 2 kHz, 30,000 train / 54,503 test, AUC. Clip files were in temporal order, and the top two teams exploited it (host topic 4472: "even the temporal ordering of labeling (positive or negative) ... might not be something reliable that we could use in our updated automated detection system").

#### Rank 1, SluiceBox: Nick Kridler, Scott Dobson (discussion/4156 comments #21933, #22410; README + code github.com/nmkridler/moby)
- **Front end:** spectrogram via `mlab.specgram` with `{'NFFT':256, 'Fs':2000, 'noverlap':192}` (code). So window 256 samples = 128 ms, hop 64 samples = 32 ms, 7.8125 Hz per frequency bin, about 59 time bins per 2 s clip (derived). No log, no mel. "I didn't have much luck with the typical audio features (mfcc's, rolloff, etc.)." Contrast enhancement: "a simple sliding mean with the a few bins in the center removed". Two enhanced images: "one with the demeaned in the frequency dimension and one demeaned in the temporal dimension". Code: first clip values to mean +/- 1.5 std, then subtract local mean excluding an inner window; vertical (frequency) version `inner=3, outer=64`, keeps first 40 frequency rows (about 0 to 305 Hz, derived); horizontal (time) version `inner=3, outer=32`, keeps first 60 rows (about 0 to 461 Hz, derived). "I tried a box filter first, but had better results if I did the template matching on two images".
- **Model / backbone:** hand-built features into sklearn `GradientBoostingClassifier`. Features:
  - Template matching: "opencv's matchTemplate", "I used around 25 templates in total" (code: `templateReduced.csv` has 25 templates, 20 chipped from H1 clips and 5 from H0 clips). "I started with just the mean spectogram, but then started chipping out examples from the data as I saw which types of calls I was getting/missing. I cleaned the templates so that they were binary masks." Code: template chipped from the frequency-demeaned training spectrogram, pixels above chip mean + 0.5 std set to 1, the rest to 0; matching uses `cv2.TM_CCOEFF_NORMED`; per template the max correlation plus its x and y location, on both enhanced images (25 x 3 x 2 = 150 features, derived from header code).
  - "The other metrics I used were based on slices in the time dimension: centroid, width, skew, and total variation." Code: these four statistics over time for each of 60 frequency rows (240 features) of the un-enhanced spectrogram.
  - Code also contains `oopsMetrics` (50 features, docstring: "Fortunate typo that has power in discrimination"), `highFreqMetrics` (4 features "designed to capture false alarms that occur at frequencies higher than typical whale calls"), and 3 `highFreqTemplate` scores from vertical-bar masks of size 12x9, 12x12, 12x6 matched on rows 38 and up.
  - GBC params (code, `submission.py`): `max_depth 8, subsample 0.5, min_samples_split 20, min_samples_leaf 20, max_features 30, n_estimators 12000, learning_rate 0.002, random_state 0`, inputs `StandardScaler`-ed.
- **Head / pooling:** not applicable (tree ensemble on max-correlation features; the max over template positions is the pooling).
- **Label handling:** binary H0/H1. Ordering feature: "The feature I derived from the ordering was just a simple sliding mean with the center removed." Code `orderMetric(truth, n)`: mean of training labels over a 2n window excluding the centre clip, n = 32 and n = 64 (the post says "64 bins and 128 bins"). For test clips the code linearly interpolates the train-label moving average onto test positions over a shared time axis (`np.interp` over (30000 + 54503) x 2 s) (code; not described in the post).
- **Loss:** GBC default deviance (code uses defaults; not stated in post).
- **Augmentation:** none stated.
- **Training schedule:** "If I do 10-fold cross validation, it matches up pretty well to my leaderboard score. I'm lazy, so I typically use 2 folds while I'm developing." Code `validate` default `nFolds=4`, contiguous folds after a seeded shuffle. Hardware, time: not stated.
- **Pseudo-labelling / distillation / semi-supervised:** none stated.
- **Inference:** blend of two GBC models, equal weight (code): model A = all metrics + 32-window ordering feature; model B = 64-window ordering feature with "no time metrics" (`useCols = range(150) + range(385,448)`); `0.5*s32 + 0.5*s64`. Post: "if I used 64 bins and 128 bins, I got similar results, but they were a little uncorrelated, so I took the average and it boosted the score a little more."
- **Reported effect of each technique (CV/LB):**
  - Templates + time-slice metrics into GBC: "~0.981" (split not stated; context is leaderboard).
  - Adding ordering: "I got a huge boost pushing it to 0.9838" (split not stated).
  - Averaging the two ordering windows: "boosted the score a little more" (no number).
  - Contrast enhancement: "The biggest gain came from trying to enhance the contrast in the images" (no number).
  - Final: private 0.98384, public 0.98410 (bank LB table).
- **What did not work:** "typical audio features (mfcc's, rolloff, etc.)"; box filter for contrast ("had better results" with the two demeaned images; no number).
- Method note: "Most of my progress has been from looking at missed detections (low probability ~0.2 or less) and then trying to create metrics to address them."

#### Rank 2, alfnie: Alfonso Nieto-Castanon (discussion/4156 comment #22461)
- **Front end:** "a formant tracking algorithm to detect a possible frequency up-sweep in the 0-400Hz range". Spectrogram params not stated. Host summary (not the team's words): "used a Viterbi algorithm to find the exact trajectories of frequency up-sweeps".
- **Model / backbone:** "a set of sound descriptors (e.g. frequency trajectory and velocity, average and variability in the frequency spectrum during the estimated sweep portion of the sound, normalized spectrum to capture possible harmonic structure, etc.)", then "a standard gradient boosted RF for classification". Hyperparameters not stated.
- **Head / pooling:** not applicable.
- **Label handling:** temporal-order information added to predictions (method of incorporation not stated).
- **Loss:** not stated.
- **Augmentation:** not stated.
- **Training schedule:** not stated.
- **Pseudo-labelling / distillation / semi-supervised:** not stated.
- **Inference:** "a simple linear post-processing (the linear combination + 1st order interaction of prediction average and prediction 'confidence' that maximized the resulting AUC measure)".
- **Reported effect of each technique (CV/LB):**
  - Audio descriptors + GB-RF + linear post-processing: "around 0.976" (split not stated).
  - Temporal order: "The rest, up to 0.984, was gained by adding temporal-order information to the predictions." Final private 0.98378, public 0.98393 (bank LB table).
- **What did not work:** not stated.

#### Rank 5, Jure Zbontar (discussion/4156 comment #22491)
- **Front end:** spectrogram (params not stated). "I tried scaling the spectrogram ... it didn't [help]" (exact: "I tried scaling the spectrogram. I was really hoping this would help a lot, but it didn't, so I decided not to use it in my model."). Crop: random 1.7 s of the 2 s clip at train time.
- **Model / backbone:** "The first two layers of my neural network contained 15 and 30 convolutional maps with kernels of size 7 x 7. The output of both layers were max-pooled, with pool size of 2 x 2 and non-overlapping regions. A fully connected layer with 200 hidden units followed." ReLU everywhere except output ("made the learning go much faster" vs tanh/sigmoid). Params not stated.
- **Head / pooling:** "The last layer was a single logistic unit." Dropout "on the input and on the fully connected layer with dropout rates of 0.2 and 0.5, respectively."
- **Label handling:** "I did not use temporal information (I shuffled the examples before training)." "a separate validation set" (size not stated).
- **Loss:** not stated (logistic output; loss name not given).
- **Augmentation:**
  - Random crop: "I selected a random 1.7 second long clip from the original training example."
  - No-call mixing: "x_new = x_orig + 0.28 * x_nocall", where x_nocall is "the spectrogram of a randomly selected training example with no whale calls"; "adding it to any training example should not change its class label".
- **Training schedule:** SGD, "batch size of 100", "learning rate was initialized to 0.1 and was multiplied by 0.99 on each epoch", "130 epochs" chosen on the validation set. "Training one network on a CPU took about 4-6 hours."
- **Pseudo-labelling / distillation / semi-supervised:** none.
- **Inference:** "predicted the probability of a whale call on the first 1.7 seconds, the middle 1.7 seconds and the last 1.7 seconds of the test clip and took the maximum". Ensemble: "combining 16 neural nets, each one initialized with a different random seed" (combination rule not stated).
- **Reported effect of each technique (CV/LB):**
  - Random crop + no-call mixing: "Using 1. and 2. gave a large improvement in generalization." (no number)
  - Single net: "0.9795 on the public leaderboard".
  - 16-seed ensemble: "my best score of 0.98067" (public, per context). Final private 0.98079 (bank LB table).
- **What did not work:** spectrogram scaling (above); "Using momentum, weight-decay or rmsprop did not help much, so I did not use them."

#### Rank 6, Daniel Nouri (discussion/4156 comments #22482, #22492; blog danielnouri.org 2014-01-10 via web.archive.org)
- **Front end:** "The spectogram was the only type of feature engineering." "my best model used as input a spectogram with size 205x160." STFT params not stated.
- **Model / backbone:** convolutional neural network; "My best single net reached an AUC of 0.978. It used five hidden layers." Blog: architectures "quite similar to those Krizhevsky had used when working with the CIFAR-10 image dataset", single-channel input. Layer widths, params not stated.
- **Head / pooling:** not stated.
- **Label handling:** "I did not use any temporal order information."
- **Loss:** not stated.
- **Augmentation:** "augmented the dataset by extracting random patches from the spectogram using a sliding window, to fight overfitting." Patch size not stated.
- **Training schedule:** not stated. Hyperparameter search: "different filter sizes, different numbers of layers, varied pooling. And different spectogram (input) sizes". Hardware (blog, describing his implementation after the contest): "a single NVIDIA GTX 580", "700x faster than real-time".
- **Pseudo-labelling / distillation / semi-supervised:** "Pre-training the net with the test data was another thing I was planning to try, but didn't get to."
- **Inference:** "Averaging over models gave me 0.981." Number of nets: three, per his redux comment #25944 ("instead of averaging three nets ... than last time").
- **Reported effect of each technique (CV/LB):**
  - Hyperparameter/architecture spread: "the resulting AUCs varied between 0.968 and 0.978" (split not stated).
  - Best single net 0.978; model averaging 0.981 (split not stated). Final private 0.98070 (bank LB table).
  - Blog: "AUC score of roughly 97% after only two days into the competition" (leaderboard).
- **What did not work:** not stated beyond aborted runs ("some experiments which I aborted after a few epochs because they didn't look promising"). Blog (post-contest, outside Kaggle): the Kaggle-trained model was "all really lousy" on continuous OSU recordings because Kaggle clips came from "a two-stage pipeline, where an automated detector would first pick out likely candidates"; he retrained from "a few hundred" examples with an active-learning loop to "some 2000 training examples".

#### Rank 7, Tree growers: Gilles Louppe, Peter Prettenhofer (discussion/4156 comment #22415; Prettenhofer quoted in #22492; code github.com/glouppe/whale-challenge not read)
- **Front end:** "PLP spectra, PLP cepstra and MFCC features at several sampling rates in order to capture local and global effects", plus "statistics (max/min/mean/var) computed over each of these sets of features". "roughly 13000 features". Window/hop, sampling rates: not stated.
- **Model / backbone:** "GradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier, AdaBoost" and "some other kind of classifiers (DBNs, kNN, ...)". Hyperparameters not stated.
- **Head / pooling:** not applicable.
- **Label handling:** "Incorporating the ordering information into our stacker, mostly like Nick did". Feature selection: "using the variable importances generated by a Random Forest and reduced our feature set to the 2000 best predictors."
- **Loss:** not stated.
- **Augmentation:** not stated.
- **Training schedule:** not stated.
- **Pseudo-labelling / distillation / semi-supervised:** not stated.
- **Inference:** "ensembling several GradientBoostingClassifier to reduce variance"; "stacking and trained a GradientBoostingClassifier on top of the predictions of each of our classifiers"; ordering fed into the stacker.
- **Reported effect of each technique (CV/LB):**
  - Best single model: GBC "around 0.973~" (split not stated).
  - GBC ensemble: "A net improvement" (no number).
  - Stacking: "improved our results further" (no number).
  - Ordering in stacker: "yielded our final results". Final private 0.97982 (bank LB table).
- **What did not work:** DBNs: "We tried Deep Belief Networks but had a hard time getting over 0.96 (both on spectrogram and mfcc)" (Prettenhofer, quoted in #22492).

#### Rank 8, sedielem: Sander Dieleman (discussion/4156 comments #22382, #22433; code github.com/benanne/kaggle-whales not read)
- **Front end:** "contrast-normalised spectrograms"; spectrogram size and normalisation were random-searched (values not stated).
- **Model / backbone:** "k-means to learn features on whitened patches extracted convolutionally" (spherical k-means per #22433: "the spherical k-means implementation"), then classifiers "SVMs / random forests / gradient boosting machines on that representation (random forests seemed to work best, in the end)". Number of centroids, patch size: not stated.
- **Head / pooling:** "then max-pooled over those".
- **Label handling:** not stated (no mention of ordering).
- **Loss:** not applicable / not stated.
- **Augmentation:** not stated.
- **Training schedule:** "This was fairly fast so I could try out a lot of parameter settings. I performed a random search over some of the parameters (spectrogram size, patch size, normalisation, etc.)". Hardware: not stated.
- **Pseudo-labelling / distillation / semi-supervised:** not stated.
- **Inference:** "averaged a few of the best models that came out of that."
- **Reported effect of each technique (CV/LB):** none given. Final private 0.97974 (bank LB table).
- **What did not work:** SVMs and GBMs implied weaker than RF ("random forests seemed to work best"), no numbers.
- Code layout per post: "the pipeline*.py files are mainly of interest, that's where the models are trained."

#### Rank 9, Paul Horsfall (discussion/4156 comment #22408)
- **Front end:** "whitened spectrogram" patches; params not stated.
- **Model / backbone:** "a convolutional net. I learned features on patches of whitened spectrogram with an RBM, then convolution/pooling". Sizes not stated.
- **Head / pooling:** "a couple of small fully connected layers on top for classification".
- **Label handling:** not stated.
- **Loss:** not stated.
- **Augmentation:** not stated.
- **Training schedule:** RBM feature learning (unsupervised) then supervised net; details not stated.
- **Pseudo-labelling / distillation / semi-supervised:** not stated beyond RBM pre-learned features.
- **Inference:** "My best score came from averaging my best two nets."
- **Reported effect of each technique (CV/LB):** none given. Final private 0.97712 (bank LB table).
- **What did not work:** not stated.

### Repos and papers
github.com/nmkridler/moby (1st); github.com/glouppe/whale-challenge (7th); github.com/benanne/kaggle-whales (8th); Nouri blog (6th). Host summary: topic 4472.

---

## the-icml-2013-whale-challenge-right-whale-redux (ICML 2013 Right Whale Redux)

### Facts
- **Dates:** 2013-05-10 → 2013-06-17. Research segment. Results presented at the ICML 2013 Workshop on Machine Learning for Bioacoustics (Description page).
- **Teams:** 129; 158 competitors; 1,005 submissions.
- **Prize:** $500: "First place - $350, Second place - $150" (Prizes page).
- **Metric:** AUC; submission `clip,probability` (Evaluation).
- **Data:** "four days of training data and three days of testing data" from MARU archival recorders, `.aif` clips; filename suffix `_1` = whale call, `_0` = noise (Data page). Host's real-world note, not enforced: "the algorithm would page in no more than five previous minutes of data at a time."
- **Limits:** 3 entries per day, 2 final submissions. Public LB = 30%. Rules: "Solutions should not analyze test data prior to making predictions (i.e. semi-supervised learning is not allowed)." Winners must post or link solutions within 7 days, OSI licence.
- **Restart because of leakage:** see Hefele's post below. The contest was relaunched on a revised dataset after he reported a leak in week 1.

### Final private LB top 10

| Rank | Team | Members | Private AUC | Public rank (score) |
|---|---|---|---|---|
| 1 | SluiceBox | Scott Dobson, Nick Kridler | 0.99379 | 1 (0.99366) |
| 2 | Swedish Chef | Christopher Hefele | 0.99302 | 4 (0.99233) |
| 3 | Daniel Nouri | Daniel Nouri | 0.99189 | 3 (0.99239) |
| 4 | Anything | Anything | 0.99187 | 9 (0.98982) |
| 5 | suli | Kevin Li, Eddy Pei-Hao Su | 0.99153 | 7 (0.99046) |
| 6 | Wayne Zhang | Wayne Zhang | 0.99118 | 10 (0.98934) |
| 7 | Brian Cheung | Brian Cheung | 0.99106 | 5 (0.99189) |
| 8 | Team Name | David Ledbetter, Jon Williams, Kristina Barkume | 0.99056 | 6 (0.99109) |
| 9 | alfnie | Alfonso Nieto-Castanon | 0.99021 | 13 (0.98474) |
| 10 | takivatan | Yu Shiu | 0.98961 | 8 (0.99034) |

### All published writeups (6 writeups found)

| Rank | Team | URL | Key idea |
|---|---|---|---|
| 1 | SluiceBox | discussion/4871#25901, #26038; code github.com/nmkridler/moby2 | Same template-matching + GBC pipeline as the first whale contest, reused templates, blend of two GBC models |
| 2 | Swedish Chef | discussion/4865 (writeups/swedish-chef-the-leakage-and-how-it-was-fixed) and discussion/4871#25925 | Leak anatomy (0.9973 AUC without audio); legit model = Kridler's released code + time-gap and second-round ordering features |
| 3 | Daniel Nouri | discussion/4871#25944, #26014 | Single dropout CNN on raw spectrograms, random 100x100 crops of 120x100, test-case mixing augmentation |
| 13 | Nico de Vos | discussion/4871 (comment) | 4-layer 2D conv on 40-mel spectrogram (0.98283 private), plus 1D conv on spectral features into a large GBM (0.98394 private); ordering tricks unsuccessful |
| 16 | Ryan Kiros | discussion/4871 (comment) | Spherical k-means on whitened patches, conv features + 2-level spatial pyramid, logistic regression; "around an hour on a GPU" |
| 17 | RightLeft | discussion/4871 (writeups/rightleft-really-curious-what-worked-for-people) | DBN (stacked RBMs, 500 logistic units/layer) on 37x40 spectrogram, pre-training then dropout, CPU-only |

### The leak (Hefele, topic 4865, 102 votes; the most-voted post in this part of the bank)
- "I found that it was possible to get an 0.9973 AUC using only leakage, without reading the audio files we were given."
- Three sources: "The distribution of file lengths (in bytes)", "The timestamp embedded in the audio clip filename (focusing mostly on the millisecond field)", "The chronological order of the clips".
- File sizes: whale files had "a very specific set of file sizes (see this 'comb-like' histogram where some files are multiples of 148 bytes plus a constant)".
- Milliseconds: "a zero in the last digit of the millisecond field was strongly predictive; using a simple test for zero as a binary feature yielded a 0.945 AUC by itself."
- Model: "A logistic regression using these simple features yielded 0.9973 AUC on the leaderboard. I used the 'glmnet' package in R".
- Fix: Cornell capped file size "so that most files were exactly 2 seconds long (8088 bytes)" and reduced the millisecond field "from 3 digits down to 1"; afterwards "the algorithm that got 0.9973 on the original dataset (using only leakage) could only achieve a 0.59 AUC on the revised dataset."
- How it was found: "After downloading the data and typing a simple 'ls -lS'".

### Decision log, rank 1: SluiceBox
Source: Kridler comments #25901 and #26038 in topic 4871; moby2 README.

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | No external-data restriction | "There weren't any restrictions on external data, so I even used the same chips from the previous data set as the templates." |
| Hypothesis | Templates should span the call variants; classifier cleans up | "This approach was sorta like trying to manually define a basis for the whale calls and then letting a classifier clean up the mess." |
| Experiment | Variable clip length; low-frequency noise | "I zero padded to 59 bins (2 seconds) ... I simply notched out the lower frequencies by making the spectrograms zero in that region. Also, I found that if I set a floor on the enhanced spectrograms it helped a little." |
| Experiment | Template selection by hand from errors | "I used the misclassified samples as a guide for identifying the different types. I didn't have an automatic process for selecting templates" |
| Evidence | 25-template baseline | "My submission with only the 25 templates produced a score of 0.99335 on the 70% holdout." |
| Decision | Final blend | "My winning submission was a blend of two models generated using sklearn's GradientBoostingClassifier." README: "One created with templates from templatesBase.csv and one created from manyMoreTemplates.csv. The final blend was equally weighted. The submission from just templatesBase.csv would have won as well." |

### Decision log, rank 2: Swedish Chef (Christopher Hefele)
Source: comment #25925 in topic 4871 (method) and topic 4865 (leak).

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | Short contest, public winning code available | "this one was just a few weeks long. So rather than start from scratch, I started with the released code. But rather than fine-tuning it, I wanted to add something new." |
| Hypothesis | Inter-clip time gap carries signal | "if there was only 0 or 1 seconds between audio clip timestamps, the probability of an upcall was cut significantly ... I suspect this might be related to how fast whales generate upcalls; maybe whales just don't sing that fast!" |
| Experiment | Ordering feature without training labels nearby | "in this contest, the test set was sampled from a different time period than the training set ... so instead I used a first-round of probability predictions (instead of 0/1 training labels) to make that average. Then, I fed that average back into the algorithm as an additional feature to make a second round of predictions." |
| Evidence | Small gain | "The second run's AUC was typically increased by a tiny bit (~0.0005), certainly less than the 0.0030+ others gained in the last contest by leveraging the ordering information." |
| Evidence (failed) | More data hurt | "I tried training on both the audio clips from the last contest as well as this one ... Performance dropped by about 0.0040 AUC on the new test set, presumably because the sets were slightly different." |
| Decision | Report the leak, compete on revised data | "In the first week of the contest, I gave Kaggle the details about the leakage I found. Cornell / Marineexplore then promptly revised the dataset, and then the competition was restarted." |

### Decision log, rank 3: Daniel Nouri
Source: comments #25944 and #26014 in topic 4871.

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | not stated | |
| Hypothesis | Same CNN as the first whale contest transfers | "I used pretty much the same technique as for the last competition: a convolutional neural net." |
| Experiment | Dropout single net instead of 3-net average | "this time I used Dropout with a single neural network, instead of averaging three nets, so it's considerably faster to train and test than last time." |
| Experiment | Architecture | "two convolutional layers (with max pooling), and then two fully connected layers before the softmax. I use dropout only on the fully connected layers ... (I believe that using normal weight decay works better for conv layers.)" |
| Evidence | Augmentation mattered | "My input is a 100x100 spectrograms taken randomly from the original 120x100 spectrogram, and a mixing of test cases as described by Jure Zbontar ... These tricks turned out to be pretty important to avoid overfitting." No CV/LB numbers stated. |
| Decision | "The only features I used were the values of the raw spectrograms." |

Note: "mixing of test cases" is Nouri's wording; the rules banned analysing test data, so whether this mixed test spectrograms or no-call training spectrograms (Zbontar's original trick) is UNVERIFIED.

### Other top-10 writeups
None beyond ranks 1 to 3 (ranks 4 to 10 posted nothing found).

### Per-writeup technique blocks (every writeup, from each team's own text)

Context (Data page, t4865): `.aif` clips from MARU recorders, "four days of training data and three days of testing data"; test sampled from a different time period than train (Hefele #25925); clips can be shorter than 2 s (Kridler #25901: "To handle the variable clip length"). Rules: "Solutions should not analyze test data prior to making predictions". Contest restarted after Hefele's leak report.

#### Rank 1, SluiceBox: Nick Kridler, Scott Dobson (discussion/4871 comments #25901, #26038; README + code github.com/nmkridler/moby2)
- **Front end:** "the same approach and code as the Marinexplore competition". Spectrogram `{'NFFT':256, 'Fs':2000, 'noverlap':192}` (code, unchanged). "I zero padded to 59 bins (2 seconds) and then did the contrast enhancement and statistics only in the valid region" (code: `if n < 59: Q = np.zeros((m,59))`). Contrast enhancement as before, "sliding mean removal in only the frequency dimension and then again in only the temporal dimension" (code: vertical `inner=3, outer=64`, keep 40 rows; horizontal `inner=3, outer=32`, keep 60 rows; clip to mean +/- 1.5 std computed over rows 7 to maxM of the valid region). Low-frequency notch: "I simply notched out the lower frequencies by making the spectrograms zero in that region" (code: rows 0 to 6 set to the mean before demeaning, i.e. below about 55 Hz, derived). Floor: "if I set a floor on the enhanced spectrograms it helped a little" (code: `Q[Q < 0] = 0.` after enhancement). Statistics computed "without any contrast enhancement".
- **Model / backbone:** sklearn `GradientBoostingClassifier`. Features: per template the max of "the maximum normalized cross correlation coefficient using openCV's matchTemplate" (code: `TM_CCOEFF_NORMED`) plus its location, on both enhanced images; plus "centroid, bandwidth, skew, and total variation from frequency bin 0 to 60". Removed vs first contest: "my oops metrics (a typo from my centroid calculation that had power last time) and the high frequency metrics" (code confirms `computeMetrics` now returns only template + time metrics). GBC params (code, `driver.py`): `max_depth 6, subsample 0.5, min_samples_split 25, min_samples_leaf 25, max_features 15, n_estimators 12000, learning_rate 0.002, random_state 1337`. Note: published `driver.py` passes `useCols=cols` with `cols` undefined in the file (column subset not recoverable from code).
- **Head / pooling:** not applicable.
- **Label handling:** templates are "a binary mask (the template)" cross-correlated with "the contrast enhanced spectrogram" (#26038). "There weren't any restrictions on external data, so I even used the same chips from the previous data set as the templates." (code: TemplateManager chips from the first contest's train set, `trainObj=old`). Template selection: "manually picked by looking at random samples and trying to identify strong trends ... I used the misclassified samples as a guide ... I didn't have an automatic process for selecting templates". No ordering feature in moby2 code or post.
- **Loss:** GBC default (code).
- **Augmentation:** none stated.
- **Training schedule:** not stated (validation code unchanged, `nFolds=4` default). Hardware/time not stated.
- **Pseudo-labelling / distillation / semi-supervised:** none.
- **Inference:** "a blend of two models generated using sklearn's GradientBoostingClassifier". README: "One created with templates from templatesBase.csv and one created from manyMoreTemplates.csv. The final blend was equally weighted." Code: `templateBase.csv` = 25 templates (identical to the first contest's `templateReduced.csv`: 20 H1, 5 H0); `manyMoreTemplates.csv` = 47 templates (34 H1, 13 H0). Post: "My baseline template list from the last competition had about 25 and this one had 40 something."
- **Reported effect of each technique (CV/LB):**
  - 25-template model alone: "0.99335 on the 70% holdout" (private). README: "The submission from just templatesBase.csv would have won as well."
  - Floor on enhanced spectrograms: "helped a little" (no number).
  - Zero padding: "was a hack, but didn't affect performance".
  - Final blend: private 0.99379, public 0.99366 (bank LB table).
- **What did not work:** first-contest code "broke because the templates were too big" for short clips (fixed by padding). Robustness: "our algorithms didn't just hold up against new data they held up to new data collected with a different sensor."

#### Rank 2, Swedish Chef: Christopher Hefele (discussion/4871 comment #25925 for the model; discussion/4865 writeup "The Leakage (and how it was fixed)")
- **Front end:** inherited from "the released code" of SluiceBox (first contest; which repo version and params he used: UNVERIFIED, presumably moby). New non-audio features from filename timestamps.
- **Model / backbone:** SluiceBox pipeline (GBC on template-matching features) "rather than fine-tuning it, I wanted to add something new". Hyperparameter changes: not stated.
- **Head / pooling:** not applicable.
- **Label handling / added features:**
  - Time gap: "the time (in seconds) between the previous audio clip and the current one; this was derived from the timestamps in the clip filenames." "if there was only 0 or 1 seconds between audio clip timestamps, the probability of an upcall was cut significantly. Generally, smaller time gaps resulted in a reduced probability of an upcall, up to about 4 seconds or so."
  - Two-round ordering feature: because "the test set was sampled from a different time period than the training set", he "used a first-round of probability predictions (instead of 0/1 training labels) to make that average. Then, I fed that average back into the algorithm as an additional feature to make a second round of predictions." (Window size not stated. Whether this conflicts with the rule against analysing test data is not discussed in the post.)
- **Loss:** not stated.
- **Augmentation:** not stated.
- **Training schedule:** not stated.
- **Pseudo-labelling / distillation / semi-supervised:** the second-round feature uses first-round test predictions (a stacking-on-own-predictions scheme), described above.
- **Inference:** two-round prediction as above.
- **Reported effect of each technique (CV/LB):**
  - Second round with prediction-average ordering feature: "The second run's AUC was typically increased by a tiny bit (~0.0005), certainly less than the 0.0030+ others gained in the last contest by leveraging the ordering information." (split not stated)
  - First contest context: averaging neighbouring training labels gave "a fair predictor (~0.7-0.8 AUC)".
  - Time-gap feature: no number.
  - Final private 0.99302, public 0.99233 (bank LB table).
- **What did not work:** "I tried training on both the audio clips from the last contest as well as this one ... Performance dropped by about 0.0040 AUC on the new test set, presumably because the sets were slightly different."
- **Leak anatomy (topic 4865, pre-restart dataset):** found via "a simple 'ls -lS'". Three sources: "The distribution of file lengths (in bytes)", "The timestamp embedded in the audio clip filename (focusing mostly on the millisecond field)", "The chronological order of the clips (ordered using the full timestamp)".
  - File size: whale files "some files are multiples of 148 bytes plus a constant"; "files with whale upcalls were larger, on average"; same-size files were not duplicates ("their md5sums differed").
  - Milliseconds: non-whale clips' ms field "almost always a multiple of 10 ms"; "a simple test for zero as a binary feature yielded a 0.945 AUC by itself"; non-whale clips "more likely to start in the first half of a given second".
  - Features used: "File size in bytes (as an integer)", "File size in bytes (as a categorical variable)", "Timestamp_milliseconds (as an integer)", "0 if timestamp_milliseconds was a multiple of 10, 1 otherwise", "0 if timestamp_milliseconds was a multiple of 10, moving average of the above 0/1 feature otherwise".
  - Model: "A logistic regression using these simple features yielded 0.9973 AUC on the leaderboard. I used the 'glmnet' package in R for logistic regression, and python to create the features." Team name at the time "Leaky Larry".
  - Fix: "Capping the file size so that most files were exactly 2 seconds long (8088 bytes)" and "Reducing the millisecond field in the filename timestamp from 3 digits down to 1"; afterwards the leak-only model "could only achieve a 0.59 AUC on the revised dataset."

#### Rank 3, Daniel Nouri (discussion/4871 comments #25944, #26014)
- **Front end:** "The only features I used were the values of the raw spectrograms." "My input is a 100x100 spectrograms taken randomly from the original 120x100 spectrogram". STFT params not stated.
- **Model / backbone:** "two convolutional layers (with max pooling), and then two fully connected layers before the softmax." Sizes not stated.
- **Head / pooling:** softmax. "I use dropout only on the fully connected layers ... (I believe that using normal weight decay works better for conv layers.)" Dropout rate, weight-decay value not stated.
- **Label handling:** not stated.
- **Loss:** not stated (softmax output).
- **Augmentation:** random 100x100 crop from 120x100; "a mixing of test cases as described by Jure Zbontar in the forum of the first competition" (whether test or no-call training spectrograms were mixed is UNVERIFIED; Zbontar's original used no-call training examples, and the rules banned analysing test data). "These tricks turned out to be pretty important to avoid overfitting." (no number)
- **Training schedule:** not stated. "considerably faster to train and test than last time."
- **Pseudo-labelling / distillation / semi-supervised:** not stated.
- **Inference:** "Dropout with a single neural network, instead of averaging three nets". Test-time cropping: not stated.
- **Reported effect of each technique (CV/LB):** none stated. Final private 0.99189, public 0.99239 (bank LB table).
- **What did not work:** not stated.

#### Rank 13, Nico de Vos (discussion/4871 comments #25871, #26005, #26017; first-contest comment #22400 for context)
- **Front end:** "spectrogram (120 ms with 60 ms overlap, 40 mel-frquency filters)". Network input "a 67x40 spectrogram". First contest (#22400): "a mel-frequency filter bank with 40 filters" via yaafe, "performed a bit better than the regular spectrogram".
- **Model / backbone:** "a 4-layer 2D convolutional network" (pylearn2, from #26005): `ConvRectifiedLinear` h0 20 channels kernel 5x5 border 'full' pool 8x4 stride 3x2; h1 40 ch 3x3 'valid' pool 4x4 stride 2x2; h2 60 ch 3x3 'valid' pool 2x2 stride 1x1; h3 80 ch 3x3 pool 2x2 stride 2x2; all `max_kernel_norm 1.9365`, `irange .04`, `W_lr_scale 0.64`. Second model: "1D convolution on a variety of common spectral features through time" (features not listed).
- **Head / pooling:** `Softmax n_classes 2, istdev .025, W_lr_scale 0.25` directly after h3 (Nouri: "the last of which feeds straight into the softmax"). Stacking: "using the 1D and 2D convolutional network outputs as inputs to a large Gradient Boosting Machine" (GBM params not stated).
- **Label handling:** "My attempts at squeezing info from ordering/temporal information were unsuccessful."
- **Loss:** not stated (softmax, pylearn2 Dropout cost).
- **Augmentation:** none stated.
- **Training schedule:** SGD `batch_size 100, init_momentum 0.5, learning_rate 0.1`, `MomentumAdjustor final_momentum 0.9, saturate int(epochs*0.8)`, `ExponentialDecay decay_factor 1.0001, min_lr 0.001`, `EpochCounter(50)`. Dropout `input_include_probs` 0.8 for h0 to h3, 0.5 for y, with matching `input_scales`.
- **Pseudo-labelling / distillation / semi-supervised:** none.
- **Inference:** GBM over the two nets' outputs.
- **Reported effect of each technique (CV/LB):**
  - 2D conv net alone: "0.98283 on private data".
  - 1D + 2D nets into GBM: "0.98394 on private data".
- **What did not work:** ordering/temporal features ("unsuccessful", no number). Nouri's diagnosis of the gap (his opinion): dropout throughout conv layers vs only on FC layers, no FC layers.

#### Rank 16, Ryan Kiros (discussion/4871 comments #25865, #26090)
- **Front end:** "whitened spectrogram patches"; spectrogram and patch params not stated.
- **Model / backbone:** "spherical k-means on whitened spectrogram patches"; "convolutional feature extraction + pooling over a 2 layer spatial pyramid"; "logistic regression classifier". Number of centroids not stated.
- **Head / pooling:** 2-level spatial pyramid pooling, then logistic regression.
- **Label handling:** not stated.
- **Loss:** logistic regression (no further detail).
- **Augmentation:** not stated.
- **Training schedule:** "Whole thing was around an hour on a GPU. Didn't tune the feature learning hyperparameters, just tried a few reasonable things." Own GPU code: "I write most of my own GPU code with CUDAMat / gnumpy."
- **Pseudo-labelling / distillation / semi-supervised:** k-means feature learning is unsupervised; nothing else stated.
- **Inference:** not stated.
- **Reported effect of each technique (CV/LB):** none given.
- **What did not work:** not stated. (Advice to RightLeft, not his own result: replace logistic units with "ReLUs or maxout and train from random initialization with dropout backprop".)

#### Rank 17, RightLeft (discussion/4871 first post, writeups/rightleft-really-curious-what-worked-for-people; reply #25994)
- **Front end:** "a short FFT to make a spectrogram of each clip (37 time samples by 40 frequency)". FFT params not stated.
- **Model / backbone:** "Deep Belief Nets (stacked Restricted Boltzmann Machines w/ 500 logistic units per layer)". Number of layers not stated.
- **Head / pooling:** not stated.
- **Label handling:** not stated.
- **Loss:** not stated.
- **Augmentation:** not stated.
- **Training schedule:** "greedy pre-training followed by dropout for a long time". Hardware: "my run of the mill laptop with just my CPU". Time: "took quite a while" (no number).
- **Pseudo-labelling / distillation / semi-supervised:** RBM greedy pre-training (unsupervised); nothing else.
- **Inference:** not stated.
- **Reported effect of each technique (CV/LB):** no numbers. Dropout vs ordinary backprop: "Ordinary back prop had a tendency to overfit the data very quickly whereas the dropout version was able to avoid that." Pre-training effect not isolated ("I never tried using the deep net without the pre-training phase").
- **What did not work:** "I toyed with a bit of model combining (random forests) but never got anything good working in that direction. I attempted improving the resolution of my features and increasing the number of parameters in my models but neither improved the performance that I got." (no numbers)

### Repos and papers
github.com/nmkridler/moby2.

---

## mlsp-2013-birds (MLSP 2013 Bird Classification Challenge)

### Facts
- **Dates:** 2013-06-17 → 2013-08-19 23:59 UTC. Research segment; IEEE MLSP 2013 workshop data competition.
- **Teams:** 79; 107 competitors; 991 submissions.
- **Prize:** $1,800: "1st place: $700, 2nd place: $600, 3rd place: $500", plus waived MLSP registration; selection requires "at least one member of each selected team attend the 2013 MLSP Conference" (Prizes page).
- **Metric:** AUC over all (recording, species) pairs: "For each recording in the test set, you will predict the probability that each species is present ... split into 1/3 'public test' and 2/3 'private test.'" Submission Id = rec_id x 100 + species (Evaluation). Whether AUC is pooled ("micro") or averaged per species was asked in topic 5333 "total AUC or AVG for leaderboard?"; competitors (e.g. Herbal Candy, "default") speak of micro-AUC (UNVERIFIED from host text).
- **Data:** "645 ten-second audio recordings collected in HJA over a two-year period", "10-second mono recordings sampled at 16kHz", 19 species; supplementary spectrograms, filtered spectrograms, segmentation, `histogram_of_segments`, segment features (Data page).
- **Data rules:** "You may use the location code (PC#)." "You MAY NOT use the time/date information encoded in the audio filenames." No external data except your own bird/non-bird segmentation annotations of the training set; "You may not do anything that requires manual/human effort in the test set." (Rules page.)
- **Limits:** 2 entries per day, 2 final. Winners: OSI licence, post or link solution in the forum within 7 days.
- **Winners page:** 1st "Gabor F." (beluga), 2nd "Nguyen T. and Ng W." (Herbal Candy), 3rd "Anil T.".

### Final private LB top 10

| Rank | Team | Members | Private AUC | Public rank (score) |
|---|---|---|---|---|
| 1 | beluga | beluga (Gabor Fodor) | 0.95611 | 3 (0.94262) |
| 2 | Herbal Candy | matcha, thomeou | 0.95049 | 2 (0.95379) |
| 3 | Anil Thomas | Anil Thomas | 0.94487 | 4 (0.93735) |
| 4 | Maxim Milakov | Maxim Milakov | 0.94134 | 1 (0.96008) |
| 5 | wweight | Ryan Keisler | 0.94061 | 5 (0.93545) |
| 6 | Windmills | hilbert-space, K-czar, Chris H. | 0.93764 | 7 (0.92371) |
| 7 | Tap & Heikki Huttunen | Heikki Huttunen, PekkaRuusuvuori, Tap, Alex Diment, Tuomas Virtanen | 0.93759 | 6 (0.93012) |
| 8 | default | default | 0.93527 | 8 (0.92133) |
| 9 | doubleshot | David Thaler | 0.93013 | 9 (0.92108) |
| 10 | JM_JD | Joseph Defretin, Julien Marzat | 0.92544 | 10 (0.92042) |

Public #1 (Milakov, 0.96008) finished 4th; he states his public score was "somewhat more optimistic than the Private one, by 0.017".

### All published writeups (7 writeups found)
Most are comments in topic 5457 "Congratulations to the winners!" (`/competitions/mlsp-2013-birds/discussion/5457`).

| Rank | Team | URL | Key idea |
|---|---|---|---|
| 1 | beluga | discussion/5457#29159, #29265; code github.com/gaborfodor/MLSP_2013 | Spectrogram image processing to extract ~6,000 patterns, template matching as features, per-species feature selection, averaged RandomForestRegressors |
| 2 | Herbal Candy | discussion/5457#29017, #29059, #29759 (model download) | Segment-level MFCC-like features clustered into two codebooks (bag of words), location priors, noise features, Extremely Randomized Trees |
| 3 | Anil Thomas | discussion/5457#29101, #29217; code github.com/anlthms/mlsp-2013 | 98 hand features (two k-means codebooks over provided segment features, band means, location, location clusters, species-at-location priors), random forest |
| 4 | Maxim Milakov | discussion/5457#29092, #29011, #29121 | Fully convolutional CNN (nnForge) on unfiltered spectrograms with a max-over-time output to handle weak labels; 50-net ensemble |
| 7 | Tap & Heikki Huttunen | discussion/5457#29009, #29057 | 6-model combination; dictionary learning (SPAMS) of spectrogram patches, atom-occurrence histograms, Extra Trees |
| 8 | default | discussion/5457#29038 | Binary relevance + RF (Weka/Mulan) on 168-dim statistical spectrum descriptors (rp_extract) + location + segment histograms |
| 9 | doubleshot | discussion/5580 (writeups/doubleshot-segmentation-system-performance) | Not a model writeup: analysis that the provided segmenter misses calls (39 labelled recordings had no segments) |

Not found: ranks 5 (wweight), 6 (Windmills), 10 (JM_JD).

### Decision log, rank 1: beluga (Gabor Fodor)
Sources: comment #29159 in topic 5457; README of github.com/gaborfodor/MLSP_2013.

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | Prior art from the whale contest | "I used similar approach as I did in the Whale Detection Challenge (WDC). The original idea to use spectrogram template matching comes from Nick Kridler." |
| Observation | Longer, uncentred recordings | "At WDC the recordings were shorter (2 sec) and more or less centered. This time I wanted to use more image processing at the pattern extraction." |
| Hypothesis | not stated as a hypothesis | |
| Experiment | Pattern extraction | "Gaussian filter for smoothing; Local gradient; Binarize (>90%); Binary Opening & Binary Closing; Fill the holes and remove small objects ... Only the single bird songs were kept. These 81 recordings gave me about 6000 patterns." |
| Experiment | Matching restricted in frequency | "eventually searched for the best match only in the frequency range of the pattern. The template matching was the most time consuming step it needed almost a day." |
| Experiment | Small-data feature selection | "Due to the small training size I used aggressive feature selection for each species ( number of selected features was less than 100 )." |
| Evidence (CV) | 10 to 20 fold CV; README: "During cross validation the submission files will be exported if the cv AUC is higher than 0.93." and "The current settings should produce submissions around 0.954 private leaderboard score." |
| Decision | Final ensemble | "My last and best uploaded model was a simple average of 23 good forests. Although the gain (ensemble - best) is not really significant (~0.001)." |
| Note | Luck | "I must admit that luck was also important to win this competition" |

Compute (README): "Intel Core i5 2500 with 16 GB RAM, Windows 7"; template matching steps "10-12 hours".

### Decision log, rank 2: Herbal Candy (matcha = Ng Hong Wei per quote attribution; thomeou)
Source: comments #29017, #29059 in topic 5457. The Winners page lists "Nguyen T. and Ng W.".

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | Location strongly predicts species | "An early submission based on just using the location information on files and returning the empirical probabilities of bird species given their location ... gave us around 0.86+??? public score, placing us 6th/8th at that time (no machine learning)." |
| Hypothesis | Pure-noise clips can be detected and zeroed | "Some of our features were deliberately designed to detect 'noise' clips ... and we had a separate class for noise in our classifier." |
| Evidence | Before any ML | "A further postprocessing used at that time to threshold all probabilities to zeros for clips with our noise feature above a certain threshold moved it to around 0.88974 (public) and 0.90834 (private) (still no machine learning yet)." |
| Experiment | Classifier choice | "even with scaling, the results of SVMs (linear and with rbf kernels) did not work well, usually reporting at least 5 to 10% lower accuracy compared to ET." |
| Evidence | Location feature value | "This gave us at least 1 to 2 percent improvement" |
| Decision | Final features | "In all the final features we have for each clip is 171 dimension (100 from first codebook, 50 from second, 19 from locations, 2 for noise features)." Classifier: Extremely Randomized Trees, CV "optimizing for micro-auc". |

### Decision log, rank 3: Anil Thomas
Sources: comments #29101 and #29217 in topic 5457; github.com/anlthms/mlsp-2013.

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | Location alone is near the benchmark | "It is possible to get a 0.84ish score with just the file names and the labels, completely ignoring the audio clips and the spectrograms!" |
| Experiment | CNN on stacked segments | "Convolutional nets is one of the approaches that I tried ... Mine plateaued out at around 0.87." |
| Observation | Segmenter misses calls | "There were many clips where the segmentation algorithm utterly failed to detect bird calls. To help with these cases, I divided each spectrogram into multiple horizontal strips and then computed the mean pixel value for each strip" |
| Decision | Drop the CNN | "I ended up not using the convolutional neural network approach that I described in the earlier post. Instead, I chose to use the provided segment features and augmented them with a few other features extracted manually." |
| Evidence | Speed | "this program completes in under a minute as opposed to the convolutional neural network one, which takes more than an hour." Final CV/LB numbers: not stated. |

### Other top-10 writeups
- **Rank 4, Maxim Milakov.** Model: CNN (nnForge), local contrast subtraction 13x13, four conv 5x5 + ReLU + max 2x2 blocks (16, 32, 64, 128 maps), final 4x4 conv to 19 maps + tanh, then "Max 32x1 subsampling layer" so each output is the max over 32 overlapping ~2 s windows. Front end: unfiltered spectrograms subsampled to 623x128. Augmentation: random cyclic time rotation up to 8. Labels: weak clip labels handled by the max layer. Inference: 5 rotations per net x 50 nets averaged. What did not work: own 10% validation did not predict public, so he used public LB; "I got 0.03 improvement for Public set and 0.01 for Private when moved from filtered spectrograms to non-filtered ones." Did not use location. Compute: not stated.
- **Rank 7, Tap & Heikki Huttunen.** "a combination of 6 models. The most significant of these was a dictionary learning approach". Did not work: "learning separate dictionaries for different species seemed good in my own CV, although leaderboard score was worse". SPAMS "about 10 times faster" than k-means. ET "Maybe half a percent better than Random Forest."
- **Rank 8, default.** Binary relevance + RF; "168-dimensional statistical signal descriptor (SSD) features ... using the rp_extract matlab code". Two models depending on whether a test clip has segments. What did not work: trusting LB over 10-fold CV; "my best model was one I had trained using the best 140 features ... giving a micro AUC of 0.94042, which would give me two places up". Merging locations 17 and 18 helped; one-hot location did not; ET inferior to RF.
- **Rank 9, doubleshot (David Thaler).** Analysis only: "140 recordings with segments and labels, 129 with neither, 14 with segments but no labels, 39 with labels but no segments"; hypothesis that the segmenter's minimum-size rule discards calls, "That may be why we all got that the location was so important."

### Per-writeup technique blocks (every writeup, from each team's own text)

*birds group source note:* Sources read in full: f5457.txt (full comment text of topic 5457), t5457.md (Q&A replies), t5580.md, gh/gaborfodor_MLSP_2013.md, gh/anlthms_mlsp-2013.md, raw6383.json (first post + every comment, full HTML), t6364.md (Milakov duration comments), web/nips4b.txt ch. 7.2 to 7.6, NIPS4B leaderboard json (Stowell rank check). Not read: Lasseck code/notes at animalsoundarchive.org, Herbal Candy model archive, beluga and anlthms source code (only READMEs), mattwescott/bird-recognition code, Milakov Google spreadsheet.

#### Rank 1, beluga (Gabor Fodor) (discussion/5457 comments #29159, #29265; README github.com/gaborfodor/MLSP_2013)
- **Front end:** spectrograms computed by himself "from the wav files"; "I was looking for interesting patterns in the original spectrograms and logarithmic transformed versions as well." Sample rate, window, hop, n_fft: not stated (data is 16 kHz per competition page). README: scripts `2a_data_preparation.py` and `2b_data_preparation_logarithm` (linear and log spectrogram variants).
- **Model / backbone:** no neural net. Pattern extraction by image processing: "Gaussian filter for smoothing; Local gradient; Binarize (>90%); Binary Opening & Binary Closing; Fill the holes and remove small objects". "Only the single bird songs were kept. These 81 recordings gave me about 6000 patterns." Features = template-matching scores of each pattern against each recording, following the scikit-image `plot_template` example, "But eventually searched for the best match only in the frequency range of the pattern." Plus "The supplemental histogram of segments features and the location information were used too." Classifier: scikit-learn RandomForestRegressor.
- **Head / pooling:** best match score per template per recording (max over time positions within the template's frequency range). Per-species regressor.
- **Label handling:** per-species models; patterns harvested only from recordings with a single species ("Only the single bird songs were kept"). "Due to the small training size I used aggressive feature selection for each species ( number of selected features was less than 100 )." Folds: "10-20 fold cross validation".
- **Loss:** not stated (RandomForestRegressor default).
- **Augmentation:** none stated.
- **Training schedule:** "During the 10-20 fold cross validation I tried scikit's RandomForestRegressor with many different parameter combinations." Hardware (README): "Intel Core i5 2500 with 16 GB RAM, Windows 7". Time: "The template matching was the most time consuming step it needed almost a day"; README: template matching steps "10-12 hours but you can run them parallel." Python 2.7.3, numpy, pandas, scipy, scikit-image, scikit-learn.
- **Pseudo-labelling / distillation / semi-supervised:** none stated.
- **Inference:** "My last and best uploaded model was a simple average of 23 good forests." README: "During cross validation the submission files will be exported if the cv AUC is higher than 0.93."
- **Reported effect of each technique (CV/LB):**
  - 23-forest average vs best single: "the gain (ensemble - best) is not really significant (~0.001)" (split not stated).
  - README: "The current settings should produce submissions around 0.954 private leaderboard score." (private)
  - Final: private 0.95611, public 0.94262 (leaderboard).
- **What did not work:** not stated. Note: "I must admit that luck was also important to win this competition". Origin: "The original idea to use spectrogram template matching comes from Nick Kridler" (Whale Detection Challenge).

#### Rank 2, Herbal Candy (matcha / Ng Hong Wei, thomeou) (discussion/5457 comments #29017, #29059, #29759)
- **Front end:** "we segmented the regions of interest within audio clips and extracted MFCC-like features (and other features) from them." Also "masking out segments in spectrograms before computing certain audio features (although I'm not sure whether I understood this correctly from my teammate)". MFCC parameters, sample rate, window: not stated. Segmentation method: not stated (own or provided: not stated).
- **Model / backbone:** bag of words: "'global' dictionaries, which were trained using KMeans. We encoded both occurrences as well as distances to centroids for the instances in found in an audio clip." Classifier: "Extremely Randomized Trees (ET) from the Scikit-learn library".
- **Head / pooling:** clip-level histogram/distance encoding over segments. Final vector: "171 dimension (100 from first codebook, 50 from second, 19 from locations, 2 for noise features)".
- **Label handling:** "we had a separate class for noise in our classifier." Location prior feature: "empirical frequency/probability of species of birds appearing at the different location" (19 dims). Multi-label scheme beyond this: not stated. CV "optimizing for micro-auc"; fold count not stated.
- **Loss:** not stated.
- **Augmentation:** none stated.
- **Training schedule:** not stated (ET hyperparameters not stated). Team spent "many weekends, holidays, and nights" on features.
- **Pseudo-labelling / distillation / semi-supervised:** none stated.
- **Inference:** noise post-processing: features "deliberately designed to detect 'noise' clips ... set the probabilities of bird species in those clips to really low probabilities, sometimes even zeros." Model archive posted (#29759, not read).
- **Reported effect of each technique (CV/LB):**
  - Location-only empirical probabilities (no ML): "around 0.86+??? public score" (public).
  - Location prior + zeroing clips whose noise feature is above a threshold (no ML): "around 0.88974 (public) and 0.90834 (private)".
  - Location feature inside the ML model: "at least 1 to 2 percent improvement" (split not stated).
  - Masking segments before audio features: "gave us a performance boost" (no number).
  - Final: private 0.95049, public 0.95379 (leaderboard).
- **What did not work:** "even with scaling, the results of SVMs (linear and with rbf kernels) did not work well, usually reporting at least 5 to 10% lower accuracy compared to ET." Multiple kernel learning not tried.

#### Rank 3, Anil Thomas (discussion/5457 comments #29101, #29217; README github.com/anlthms/mlsp-2013)
- **Front end:** final model uses provided supplementary data: provided segment features, provided segment count, spectrograms (strip means). "I did not attempt segmentation". Sample rate/STFT: not stated.
- **Model / backbone:** random forest on 98 hand features ("the rest of the code is just boilerplate multilabel multiclass classification"). Features:
  - 0 to 59: k-means codebooks over provided segment features, occurrence counts per recording, "two codebooks - one with 50 clusters and the other with 10."
  - 60: number of segments (from supplemental data).
  - 61 to 76: "divided each spectrogram into multiple horizontal strips and then computed the mean pixel value for each strip, only considering pixel values above a threshold. 16 strips". Threshold value not stated.
  - 77: location.
  - 78: locations "clustered ... by eye into 6 bins".
  - 79 to 97: per-species location priors "count(occurrence of species at location) / count(total samples at location)".
- **Head / pooling:** not applicable (clip-level features). RF hyperparameters: not stated.
- **Label handling:** multilabel multiclass; scheme not stated. Folds: not stated.
- **Loss:** not stated.
- **Augmentation:** none in final model.
- **Training schedule:** "this program completes in under a minute as opposed to the convolutional neural network one, which takes more than an hour."
- **Pseudo-labelling / distillation / semi-supervised:** none stated.
- **Inference:** not stated beyond RF probabilities.
- **Reported effect of each technique (CV/LB):**
  - Location priors alone (no audio): "It is possible to get a 0.84ish score with just the file names and the labels" (split not stated).
  - Feature importance ranking published; top features "[10, 76, 9, 8, 6, 15, 7, 11, 2, 1, ...]" (codebook bins and strip 76 lead).
  - Final: private 0.94487, public 0.93735 (leaderboard). CV numbers: not stated.
- **What did not work:** CNN on stacked segments: "Mine plateaued out at around 0.87." CNN details: segments cut from filtered spectrograms and stacked along time, width truncated at 256 px; segment shuffling to generate more versions; images scaled down by 2; 16384 input nodes; two conv layers (70 then 30 maps), 15x15 filters, 2x2 pooling, tanh; 1000-node tanh hidden layer; 19 sigmoid outputs; test-time max over multiple shuffled versions. "I tried extending the hidden layer and feeding the extra nodes with locations (encoded as indicator variables), but couldn't get it to work."

#### Rank 4, Maxim Milakov (discussion/5457 comments #29092, #29011, #29121, Q&A replies #30526, #30541)
- **Front end:** "Non-filtered spectrograms were used for training and testing ... They were 2x2 subsampled to images of size 623x128." Confirmed as whole 10 s clips (#30541: "Yes."). STFT parameters: not stated (provided spectrograms implied by "Non-filtered" vs filtered; UNVERIFIED whether he computed his own).
- **Model / backbone:** CNN in nnForge (his own library, CPU and GPU backends). Layers: local contrast subtractive layer, Gaussian window 13x13; conv 5x5 1 to 16 maps, ReLU, max 2x2; conv 5x5 16 to 32, ReLU, max 2x2; conv 5x5 32 to 64, ReLU, max 2x2; conv 5x5 64 to 128, ReLU, max 2x2; conv 4x4 128 to 19, tanh. Output (32x1, 19 maps); each output neuron sees a "124x124 window of the input configuration, which corresponds to 2 seconds", stride 16. Params: not stated.
- **Head / pooling:** "Max 32x1 subsampling layer": "the probability of the bird singing in 10 seconds interval is the max probability of its singing in 32 overlapping intervals."
- **Label handling:** weak clip labels handled by max over time. Targets: "-1 for bird classes absent in the sample and +1 for those present" (#30526). Validation: "Initially I had 10% of the training data set aside for the validation (I couldn't afford doing cross-validation)", later used all training data and Public LB for decisions. Location: not used ("by the end of the contest I simply forgot about this data existence"). Time: not used.
- **Loss:** not stated.
- **Augmentation:** "each sample was randomly cyclically rotated in time dimension by up to 8 neurons".
- **Training schedule:** "Stochastic Diagonal Levenberg Marquardt method in 200 epochs." "Dropout regularization was applied to the input neurons of the last and penultimate convolutional layers, with 10% of neurons dropped out." "50 CNNs were trained, each started with its own random weights." Batch, LR, hardware, time: not stated.
- **Pseudo-labelling / distillation / semi-supervised:** none.
- **Inference:** "each sample was run through the single network 5 times, each with small cyclic rotation; the results of these 5 runs were averaged. These averaged results from 50 CNNs were averaged again, normalized to fit into (0, 1) interval".
- **Reported effect of each technique (CV/LB):**
  - Filtered to non-filtered spectrograms: "I got 0.03 improvement for Public set and 0.01 for Private".
  - Final: private 0.94134 (4th), public 0.96008 (1st). "Public score somewhat more optimistic than the Private one, by 0.017."
- **What did not work:** 10% hold-out "doesn't predict public score"; tuning on Public: "I tried my best to avoid overtraining and fitting the Public part ... I didn't do it perfectly" and "the public score was a bad predictor for the private one even in the very beginning." Full idea log in a Google spreadsheet (not read).

#### Rank 7, Tap & Heikki Huttunen (discussion/5457 comments #29009, #29057)
- **Front end:** spectrogram patches; "130000 patches of size 50 x 20" used for dictionary learning. Spectrogram parameters (own or provided, filtered or not): not stated.
- **Model / backbone:** "a combination of 6 models. The most significant of these was a dictionary learning approach, where we learned a dictionary of typical patches in the spectrograms." Dictionary learnt with SPAMS. Classifier: "Extremely randomized trees from Sklearn". The other 5 models: not stated.
- **Head / pooling:** "the histogram of occurrences of the atoms; i.e., how often any of these patches matches well the patches found in the spectrogram." "In our encoding all matches were treated equal regardless of how good the match was."
- **Label handling:** global (unsupervised, all recordings) dictionary in final. Folds: own CV, count not stated.
- **Loss:** not stated.
- **Augmentation:** none stated.
- **Training schedule:** not stated.
- **Pseudo-labelling / distillation / semi-supervised:** dictionary "learned ... in an unsupervised manner for all the recordings" (whether test recordings were included: not stated).
- **Inference:** combination of 6 models; weights/method not stated.
- **Reported effect of each technique (CV/LB):**
  - ET vs RF: "Maybe half a percent better than Random Forest." (split not stated)
  - SPAMS vs k-means: "about 10 times faster, although some experiments showed slightly worse performance."
  - Final: private 0.93759, public 0.93012 (leaderboard).
- **What did not work:** class-wise dictionaries: "learning separate dictionaries for different species seemed good in my own CV, although leaderboard score was worse. In fact, all submissions with a global dictionary were better than class-wise dictionaries (and I did not select these as the final submission)." Suspected CV construction error (ESL section 7.10.2). K-means "too slow".

#### Rank 8, default (discussion/5457 comment #29038)
- **Front end:** "168-dimensional statistical signal descriptor (SSD) features, extracted from the wav files ... using the rp_extract matlab code." Plus provided histogram of segments (100) and "self-extracted features from rectangle features ... (mean and stddev of height, weight and area of rectangles)" (6). Location (1). SSD parameters: not stated.
- **Model / backbone:** "binary relevance + random forest (RF), similar to the baseline." Weka and Mulan.
- **Head / pooling:** two models: "One using location information plus SSD features and one using location plus SSD features plus the histogram of segments features, plus [rectangle features]. For test instances without segments, the former model was used, while for test instances with segments the latter was used."
- **Label handling:** binary relevance; location values 17 and 18 merged. 10-fold CV.
- **Loss:** not stated.
- **Augmentation:** none stated.
- **Training schedule:** "For each model we optimized the depth of the trees and the number of features based on micro AUC using 10-fold cross-validation." Both models "trained from all training examples".
- **Pseudo-labelling / distillation / semi-supervised:** none.
- **Inference:** routing by whether the test clip has segments.
- **Reported effect of each technique (CV/LB):**
  - SSD features: "What boosted performance significantly" (no number).
  - Merge locations 17 and 18: "This helped" (no number).
  - Segments-only model instead of the two-model routing: private micro AUC "0.93960" (better than the submitted one).
  - Chi-squared selection, best 140 of 275 features: private micro AUC "0.94042, which would give me two places up in the leaderboard."
  - Final: private 0.93527, public 0.92133 (leaderboard).
- **What did not work:** "for other geographically related locations, merging values did not help. Converting location information to multiple binary features did not help." Feature selection: "cross-validation was showing quite improved performance, while leaderboard performance was not" (he then trusted LB, wrongly: "I should have trusted the 10-fold CV results"). ET "inferior to RF" (possibly due to his Weka ET adaptation for nominal location).

#### Rank 9, doubleshot (David Thaler) (discussion/5580, writeup "Segmentation system performance")
- Not a model writeup: no front end, model, loss, augmentation, schedule or inference described (all not stated).
- **Label handling / data analysis:** crosstab of the provided segmentation vs labels: "140 recordings with segments and labels; 129 with neither; 14 with segments but no labels; 39 with labels but no segments". "82 recordings with 1 label, and of those 31 had no segments (38%) ... of the 50 recordings with 2 labels, 7 had no segments (14%). Note that 0.14 is about 0.38^2. It suggests that we're getting no segments for up to 38% of the calls".
- **Hypothesis:** the segmenter's minimum-size rule ("Any regions in the binary mask less than 90% of this size are discarded", quoted from the segmentation paper; size ~160 ms x ~300 Hz) drops small or split calls; "if it gets a zero vector, then all it can do is fall back of the prior and the location. That may be why we all got that the location was so important." (hypothesis, not tested)
- **Reported effect:** none. Final: private 0.93013, public 0.92108 (leaderboard).
- **What did not work:** not stated.

### Repos and papers
github.com/gaborfodor/MLSP_2013 (1st, includes model archive); github.com/anlthms/mlsp-2013 (3rd); nnforge.org (4th's library). Unverified third-party repo: github.com/bojanvujatovic/kaggle-MLSP (rank unknown).

---

## multilabel-bird-species-classification-nips2013 (NIPS4B 2013 Bird Song Challenge)

### Facts
- **Dates:** 2013-10-16 21:40 UTC → 2013-11-24 23:59 UTC. Working notes deadline 2013-11-29 (NIPS format).
- **Teams:** 32; 39 competitors; 405 submissions. Knowledge prize.
- **Metric:** AUC over (file, class) pairs; ID = `<testfile>.wav_classnumber_<k>` (Evaluation).
- **Data:** 687 training files, 1,000 test files, 44.1 kHz SM2 recordings; "Each of the 87 classes should be predicted in the 1000 test files"; classes include "7 insects and a batracian"; an 'empty class' not to be predicted; baseline 17-coefficient MFCC features (frame 11.6 ms, shift 3.9 ms) supplied (Data page). Lasseck's note: "nearly 2 hours of recordings ... clips ranging from 0.25 to 5.75 seconds".
- **Rules:** "External data is not allowed." Data copyrighted by Y. Bas (BIOTOPE) and H. Glotin, use restricted to the challenge. 2 entries per day, up to 5 final (API `numScoredSubmissions` 5). Public LB 33%.
- **Leakage ruling (topic 6364 "potential leakage", 2013-11-22):** organiser H. Glotin: "a) The clips' duration must not be integrated into the classifier. b) The clips' filename must not be integrated into the classifier. but c) The noise contained into the file can be integrated" and "Transductive methods are allowed, but they must not use clips' duration * Entries with clips' duration get disqualified *". Top-5 teams had to submit their script; "If the corresponding code gives out different AUC from the leaderboard, we confirm that we will disqualify the corresponding run." Milakov: using duration was worth "about 0.01 on public testing dataset", and he marked submissions without it.
- **Proceedings:** "Proc. of int. symp. Neural Information Scaled for Bioacoustics", joint to NIPS 2013, ed. Glotin et al., sabiod.org/nips4b (PDF: sabiod.lis-lab.fr/documents/NIPS4B2013_book.pdf). Chapter 7 holds team working notes.

### Final private LB top 10

| Rank | Team | Members | Private AUC | Public rank (score) |
|---|---|---|---|---|
| 1 | Mario | adsr (Mario Lasseck) | 0.91751 | 3 (0.91849) |
| 2 | les bricoleurs | Matt Wescott, dima42 | 0.91577 | 1 (0.92251) |
| 3 | Rafael | Ilyas Potamitis | 0.91251 | 2 (0.91886) |
| 4 | DB2 | George Zhao, Walt Chan, Xiaohui Li | 0.89624 | 6 (0.89740) |
| 5 | Maxim Milakov | Maxim Milakov | 0.89568 | 10 (0.89221) |
| 6 | ELM@KE | ELM@KE | 0.89525 | 4 (0.90103) |
| 7 | KazAnova | Marios Michailidis | 0.89411 | 7 (0.89635) |
| 8 | ABIA | Dong-Hyun Lee, Jinseok Nam | 0.89374 | 5 (0.90090) |
| 9 | beluga | beluga | 0.89319 | 11 (0.88949) |
| 10 | Luca Massaron | Luca Massaron | 0.89040 | 8 (0.89574) |

### All published writeups (9 writeups found)

| Rank | Team | URL | Key idea |
|---|---|---|---|
| 1 | Mario (Lasseck) | NIPS4B proceedings ch. 7.2 pp. 176 to 181 "Bird Song Classification in Field Recordings: Winning Solution for NIPS4B 2013 Competition"; forum discussion/6383 (comment by adsr); code/notes www.animalsoundarchive.org/RefSys/Nips4b2013.php (UNVERIFIED, not fetched) | Median-clipping segmentation, template matching of 9,198 training segments (Fodor's method via OpenCV) + file and segment statistics, per-class feature selection, ExtraTreesRegressor per class |
| 2 | les bricoleurs | discussion/6383 "Reflections" (writeups/les-bricoleurs-reflections); comment by Matt Wescott; code github.com/mattwescott/bird-recognition | Half-second overlapping windows of custom MFCCs (PCA-summarised), labels copied to each window, RF with 87 binary outputs, window probabilities averaged |
| 3 | Rafael (Potamitis) | discussion/6383 (comment by Ilyas Potamitis) | Binary-relevance RF on three feature sources: ROI-enhanced band statistics, k-means-coded ROI measurements, frequency-gated normalised cross-correlation |
| 4 | DB2 | NIPS4B proceedings ch. 7.6 (Chen W., Zhao G., Li X.) | Windowed MFCC statistics, linear blend of GBM, RF and elastic-net GLM |
| 5 | Maxim Milakov | discussion/6383 (comment) | 50 CNNs (nnForge) on 786x140 spectrograms, time-rotation and frequency-shift augmentation |
| 6 and 8 | ELM@KE and ABIA | NIPS4B proceedings ch. 7.4 (Mencia, Nam, Lee); discussion/6383 comment by Jinseok Nam | Unsupervised feature learning (random patches, denoising autoencoder, convolution) on MFCCs; single-hidden-layer NN (ABIA, 8th); merged rankings of SVM + random decision trees (ELM@KE, 6th) |
| 10 | Luca Massaron | NIPS4B proceedings ch. 7.5 | Vowpal Wabbit logistic + hinge models on sliding MFCC windows, then scikit-learn GradientBoostingClassifier ensemble |
| 11 | danstowell | NIPS4B proceedings ch. 7.3 (Stowell, Plumbley) "Feature design for multilabel bird song classification in noise" | Not read in full (2-page note); rank 11 from comment attribution, UNVERIFIED |

Not found: rank 7 KazAnova, rank 9 beluga (beluga only commented on leakage).

### Decision log, rank 1: Mario Lasseck
Source: NIPS4B proceedings ch. 7.2. No forum numbers beyond "achieves an Area Under the Curve of 91.7%".

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | Segmentation is the lever | "The method of segmentation has a big influence on classification results. Several different approaches were tested. The one that works best regarding leaderboard score is surprisingly simple." |
| Experiment | Median clipping | "each pixel value is set to 1 if it is above 3 times the median of its corresponding row (frequency band) AND 3 times the median of its corresponding column (time frame), otherwise it is set to 0." |
| Hypothesis | Reuse MLSP winner's matching | "a variation of Fodor's method [1] is used which was already successfully applied in the MLSP 2013 Competition." |
| Experiment | Per-class feature restriction | "only those belonging to segments extracted from training files associated with the corresponding target sound class are included. This way the number of features ... can be reduced significantly which produces much better classification results." |
| Evidence | Ablation on private LB | "Just with Segment-Probabilities, using the same parameter settings as mentioned above, a score of 91.6% AUC on the private leaderboard can be achieved. A score around 84% is achievable using File- and Segment-Statistics exclusively." |
| Decision | Classifier and averaging | "For each sound class an ensemble of randomized decision trees (sklearn.ensemble.ExtraTreesRegressor) is applied ... During 12-fold cross validation the probability of each sound class in all test files is predicted and at the end, after removing the lowest and highest value, averaged." |

Numbers: 9,198 training and 16,726 test segments; 81 file/segment statistics + 9,198 segment-probability features. Compute: not stated.

### Decision log, rank 2: les bricoleurs (Matt Wescott, dima42)
Source: topic 6383 first post and Wescott's comment. "All scores are for the private leaderboard unless noted otherwise."

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | Prior-only baseline | "my teammate Matt submitted empirical probabilities for each bird, which got an AUC of 0.64" |
| Experiment | Copy a published method | "Our first 'real' model ... was as close of a copy as we could make of Olivier Dufour's paper ... OneVsRestClassifier with SVC as the base ... This achieved a score of 0.87." |
| Experiment | 87 binary RF outputs (idea from beluga's MLSP code) | "turn the problem into a 87 yes-or-no output problem, and plugged it into a random forest ... This achieved a result of 0.893." |
| Evidence | Tuned MFCCs: public up, private flat | "These changes improved our public score by 0.005 and our CV score by 0.005, but did not change the private score (so we were still at 0.89)." |
| Evidence (failed) | Quantile-Hausdorff multi-instance features | "it did not outperform the simpler solution of distributing the labels to each window, and we'd love to know why." Custom gain-ratio criterion "did not help us". |
| Decision | Recipe | "split each clip into half-second windows overlapping by 80% ... use a random forest classifier with 87 yes/no outputs; average the probabilities for each window to get the probability for the entire clip" (~0.895). |

### Decision log, rank 3: Rafael (Ilyas Potamitis)
Source: Potamitis comment in topic 6383.

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | not stated | |
| Experiment | Source 1 alone | "Partition the picture in 16 equal horizontal bands and derive mean, std, median, kurtosis and 90% percentile ... Only with these you get about 86.5 on both leaderboards." |
| Experiment | Source 2 | "These measurements are coded using 3 Kmeans of 75, 25 and 15 centres ... HOGs did not work for me and the gain was only getting to a final about 88%." |
| Hypothesis | Belunga/Kridler cross-correlation is the strongest feature, but too slow; gate it | "I calculate cross-correlation only if a ROI of training set fits a ROI of test set in terms of frequency range and duration ... Belunga's is a bit more accurate I admit but takes too much time" |
| Evidence | Seed averaging | "Averaging over 10 models with different seeds unexpectedly gave a boost from 90.6 to 91.6 in the public ldb." |
| Decision | Post-processing | "The rest was by putting the last 15 lower probs per recording to a v.small costant." |

### Other top-10 writeups
- **Rank 4, DB2.** MFCC (17 coeffs incl. energy) windowing with overlap, "silence removal", velocity/acceleration statistics; GBM, RF, Lasso/elastic-net GLM; linear blending. Augmentation, compute, failures: not stated.
- **Rank 5, Maxim Milakov.** 280-bin spectrograms, 2x2 subsampled to 786x140, short clips duplicated to fill; SDLM training 150 epochs; dropout 10% on last 3 trainable layers; random cyclic time rotation up to 8 and frequency shift up to 3; 50 CNNs x 3 rotations averaged. Did not work / caveat: clip duration feature banned (worth ~0.01 public).
- **Rank 6 ELM@KE and rank 8 ABIA (proceedings ch. 7.4; Nam comment).** "Time-delay neural networks on either spectrograms or MFCCs: 0.86"; "Unsupervised feature learning from MFCCs + single hidden layer neural networks: 0.89". The NN "obtained the 5th rank on the public test set and the 8th rank on the private test set"; merging SVM + RDT rankings "reach the 4th and 6th positions on the public and private leaderboard". Post-hoc: "if we had submitted a joined prediction of all three approaches, we would have been ranked 4th on both test sets." Noted "an important discrepancy between the CV estimations on the training set and the test set results". Max pooling got stuck, so stochastic pooling was used.
- **Rank 10, Luca Massaron (ch. 7.5).** Final "0.89575 in the public leaderboard and 0.89041 in the private one"; 87 Vowpal Wabbit logistic then hinge models on 20-row sliding MFCC windows (340 variables), averaged (public 0.87791 / private 0.87120); a GBC alone 0.87779 / 0.87143; final integrates both.

### Per-writeup technique blocks (every writeup, from each team's own text)

#### Rank 1, Mario (Mario Lasseck) (NIPS4B proceedings ch. 7.2 pp. 176 to 181; forum comment in discussion/6383)
- **Front end:** "Audio files are first resampled to 22050 Hz. After applying the STFT using a hanning window with a size of 512 samples and 75% overlap the resulting spectrogram is normalized to a maximum of 1.0. The 4 lowest and 24 highest frequency bins are removed, leaving 228 frequency bins ... approximately 170 to 10000 Hz." Segmentation by median clipping: "each pixel value is set to 1 if it is above 3 times the median of its corresponding row (frequency band) AND 3 times the median of its corresponding column (time frame), otherwise it is set to 0." Then "closing, dilation, median filter"; connected pixels above a size become segments, bounding rectangle enlarged slightly. "9198 segments from the training data and 16726 segments from the test recordings."
- **Model / backbone:** features from three sources: File-Statistics (min, max, mean, std of the unprocessed spectrogram, plus the same for "16 equally sized and distributed frequency bands"); Segment-Statistics (segment count; min, max, mean, std of width, height, frequency position); Segment-Probabilities via "a variation of Fodor's method": highest normalized cross-correlation of each training segment in every file. "A Gaussian blur with a sigma of 1.5 is applied to segment and target spectrogram before matching. Best matches are only searched for within the frequency range of the segment (± a small tolerance of 4 pixels). Unlike Fodor, the template matching uses only absolute-intensity spectrograms and for better performance the OpenCV library [4] is used." "81 features per file scaled to the range [0 1]" + "9198 features per file". Classifier: "sklearn.ensemble.ExtraTreesRegressor" per class.
- **Head / pooling:** max match score per template per file.
- **Label handling:** "turned into 87 individual classification problems." Per-class feature selection: each class uses all statistics but only the Segment-Probabilities "belonging to segments extracted from training files associated with the corresponding target sound class" (example: class 86 in 8 training files, only their segments used). 12-fold CV; per-class scores via 3-fold CV (Table 1, values not extracted from the PDF text).
- **Loss:** not stated (regressor default).
- **Augmentation:** none stated.
- **Training schedule:** "The number of estimators is chosen to be twice the number of selected features per class but not greater than 500. The winning solution considers 4 features when looking for the best split and requires a minimum of 3 samples to split an internal node." Hardware/time: not stated.
- **Pseudo-labelling / distillation / semi-supervised:** none stated.
- **Inference:** "During 12-fold cross validation the probability of each sound class in all test files is predicted and at the end, after removing the lowest and highest value, averaged." (trimmed mean over 12 fold models)
- **Reported effect of each technique (CV/LB):**
  - Segment-Probabilities only: "a score of 91.6% AUC on the private leaderboard".
  - File- and Segment-Statistics only: "A score around 84%" (private implied, split not explicitly stated).
  - Per-class feature restriction: "produces much better classification results" (no number).
  - Segmentation: "The method of segmentation has a big influence on classification results. Several different approaches were tested. The one that works best regarding leaderboard score is surprisingly simple." (others not named)
  - Final: "Area Under the Curve of 91.7%"; leaderboard private 0.91751, public 0.91849.
- **What did not work:** not stated (only that other segmentation approaches did worse). Weak class example: European Serin (class 66) "feature ranking ... is partly incorrect". Code at animalsoundarchive.org: not read, UNVERIFIED.

#### Rank 2, les bricoleurs (dima42, Matt Wescott) (discussion/6383 "Reflections" first post; Wescott comment; code github.com/mattwescott/bird-recognition not read)
- **Front end:** custom MFCCs adapted from James Lyons' code: "We cut off frequencies below 500hz ... changed the scale from Mel ... to include a custom corner frequency (we used 1500hz) ... reduced the coefficients used to 14 of 21." Windowing: "split each clip into half-second windows overlapping by 80%". Window features: started as per-window mean of each MFCC ("16 features for each window" in short version), final: "features out of each MFCC row using the first three coefficients from PCA ... Each training example is of shape 14x3". Frame length "one MFCC frame (~6 ms)". "None of these parameters should be assumed tuned".
- **Model / backbone:** random forest (scikit-learn) "with 87 yes/no outputs"; forests upped "from 25 to 250" trees.
- **Head / pooling:** "use the mean, rather than max, window-probabilities to determine the clip-probabilities".
- **Label handling:** "distributing the labels from each audio clip to each window in that clip" (acknowledged false positives). 87 binary outputs, idea "from reading beluga's code". 10-fold CV ("we optimized mostly for CV score rather than leaderboard score (though the trends matched pretty well)").
- **Loss:** not stated. Custom gain-ratio split criterion tried (failed).
- **Augmentation:** none stated.
- **Training schedule:** borrowed "16GB of ram"; python/scikit-learn/pandas. Time: not stated.
- **Pseudo-labelling / distillation / semi-supervised:** none.
- **Inference:** mean of window probabilities per clip. Code "will currently give results within 0.0005 of our best results".
- **Reported effect of each technique (CV/LB):** ("All scores are for the private leaderboard unless noted otherwise.")
  - Empirical class priors: "AUC of 0.64".
  - Copy of Dufour's paper (OneVsRestClassifier + SVC): 0.87.
  - 87 yes/no outputs into random forest: 0.893.
  - Custom MFCC (500 Hz cut, 1500 Hz corner, 14 of 21 coeffs): "improved our public score by 0.005 and our CV score by 0.005, but did not change the private score (so we were still at 0.89)."
  - Window mean of MFCCs instead of Dufour's abs sums/variances + deltas: 0.905.
  - Averaging to PCA (3 components): "improved results by only 0.003".
  - Shorter windows + mean instead of max pooling: 0.91.
  - 25 to 250 trees: 0.915.
  - 10-fold CV "0.943 +/- 0.010".
  - Neighbour-smoothing (0.8 own + 0.1 previous + 0.1 next clip) would raise public and private "by 0.002"; not selected (leakage concern).
  - Final: private 0.91577, public 0.92251 (leaderboard).
- **What did not work:** "Quandorff" multi-instance features (Hausdorff with quantiles): quantiles "improved performance substantially compared to the unmodified Hausdorff metric. Even so, it did not outperform the simpler solution of distributing the labels to each window". Custom gain ratio criterion "did not help us". Syllable detection instead of all windows: "did not succeed". Sequential classifier chain capturing class correlation (Matt attempted): "we likewise did not get any useful information out of it". Never tried priors or clip lengths (noted "0.65 auc for empirical probabilities and 0.6 auc for sound clip length").

#### Rank 3, Rafael (Ilyas Potamitis) (discussion/6383 comment)
- **Front end:** spectrogram treated as a picture; ROI extraction by image morphology (references MATLAB image enhancement and scikit-image `plot_morphology`); "superimpose ROI's on the initial spectrogram and keep only the enhanced spectrum". STFT parameters: not stated.
- **Model / backbone:** "RF in a multilabel setting (so called Binary Relevance)". Code given: selector `RandomForestClassifier(n_estimators=80)` used to `transform` (feature selection), then `OneVsRestClassifier(RandomForestClassifier(n_estimators=250, criterion='entropy', max_depth=None, min_samples_split=4, min_samples_leaf=3, max_features='auto', bootstrap=True, oob_score=True))`. Features column-stacked from 3 sources:
  - Source 1: "Partition the picture in 16 equal horizontal bands and derive mean, std, median, kurtosis and 90% percentile" (5x16 = 80 features).
  - Source 2: bag of ROI measurements (all scipy.ndimage measurements + angle, bandwidth, duration) "coded using 3 Kmeans of 75, 25 and 15 centres" (100 features).
  - Source 3: normalized cross-correlation of ROIs with spectra (beluga/Kridler), 687x33000 matrix, gated: "I calculate cross-correlation only if a ROI of training set fits a ROI of test set in terms of frequency range and duration. This leads to most correlations to be set to 0 without being calculated."
- **Head / pooling:** clip-level features; none beyond that.
- **Label handling:** "train_y is the given 687x88 binary matrix of species ( I include noise class and then remove it during submission)". Folds: not stated.
- **Loss:** RF entropy criterion.
- **Augmentation:** none stated.
- **Training schedule:** not stated beyond RF parameters. beluga's full matching "takes too much time for this competition (many days on an I7 16GB RAM)".
- **Pseudo-labelling / distillation / semi-supervised:** none.
- **Inference:** "Averaging over 10 models with different seeds"; "putting the last 15 lower probs per recording to a v.small costant."
- **Reported effect of each technique (CV/LB):**
  - Source 1 only: "about 86.5 on both leaderboards".
  - Adding Source 2: "the gain was only getting to a final about 88%".
  - 10-seed averaging: "boost from 90.6 to 91.6 in the public ldb".
  - Bottom-15 clamp: "The rest was by" (no separate number).
  - Final: private 0.91251, public 0.91886 (leaderboard).
- **What did not work:** other band statistics "(entropy, skewness etc). Did not work." "HOGs did not work for me". Full (ungated) cross-correlation "a bit more accurate" but too slow.

#### Rank 4, DB2 (Wei Chen, Gang Zhao, Xiaohui Li; Kaggle members George Zhao, Walt Chan, Xiaohui Li) (NIPS4B proceedings ch. 7.6; Walt Chan comment in discussion/6383)
- **Front end:** provided MFCCs, "17 mfcc ... feature vectors, including energy"; "following [1] [Dufour] to do the Windowing, silence removal and feature extraction step." Forum: "We design 17*6 features with windows size 300 and 0.8 overlapping. Our approach is based on the original MFCC data without change." Paper: statistics "such as velocity acceleration etc." The 6 statistics per coefficient: not itemised.
- **Model / backbone:** GBM (R gbm), RandomForest (500 trees), Lasso and elastic-net GLM (R glmnet). "87 yes/no classifier".
- **Head / pooling:** window-to-clip aggregation: not stated.
- **Label handling:** 87 binary classifiers. 10-fold CV for blending.
- **Loss:** not stated.
- **Augmentation:** not stated.
- **Training schedule:** two-step: train on train-minus-validation, store validation predictions; retrain on all data with same meta-parameters, store test predictions. GBM tree count etc. not stated.
- **Pseudo-labelling / distillation / semi-supervised:** none.
- **Inference:** "linear blending"; inputs normalized to [0, 1]; "the coefficients are determined by cross-validation performance on average precision. For validation we use 10-fold cross-validation." Weights: not stated.
- **Reported effect of each technique (CV/LB):** (Table 1)
  - GBM: public 88.762%, private 88.732%.
  - RandomForest: public 88.850%, private 88.239%.
  - GLMNET: public 86.079%, private 86.332%.
  - Blending: public 89.740%, private 89.624%.
  - Per-class: classes 38/57/80 AUC "more than 98 %"; 20/66/78/85 hardest (suspected data sparsity).
- **What did not work:** classifier chain (forum): "We can train 87 classifiers sequentially and use the previous output probabilities as next classifiers features input. The order is random ... we tried it but fails....still don't know why".

#### Rank 5, Maxim Milakov (discussion/6383 comment; t6364 leakage comments)
- **Front end:** "All raw wave files were converted into spectrograms with 280 frequency bins ... 2x2 subsampled to images of size 786x140. If the image was smaller in time dimension then I just duplicated it to fill the large image." Window/hop: not stated.
- **Model / backbone:** CNN in nnForge release v1.1.0. Layer stack for this competition: not stated (project file attached, not read). UNVERIFIED whether it matches his MLSP max-over-time design.
- **Head / pooling:** not stated.
- **Label handling:** not stated.
- **Loss:** not stated.
- **Augmentation:** "randomly cyclically rotated in time dimension by up to 8 neurons and shifted in frequency dimension by up to 3 neurons".
- **Training schedule:** "Stochastic Diagonal Levenberg Marquardt method in 150 epochs. Dropout regularization was applied to the input neurons of the 3 last layers with trainable parameters, with 10% of neurons dropped out." "50 CNNs were trained, each started with its own random weights."
- **Pseudo-labelling / distillation / semi-supervised:** none.
- **Inference:** "each sample was run through the single network 3 times, each with small cyclic rotation ... averaged. These averaged results from 50 CNNs were averaged again, normalized to fit into (0, 1)".
- **Reported effect of each technique (CV/LB):**
  - Clip duration feature (banned): "The difference was about 0.01 on public testing dataset." He "marked 5 submissions without clip durations".
  - Final: private 0.89568, public 0.89221 (leaderboard). He reported a submission-selection bug: "My actual score should be lower; I should have swapped places with DB2 team." (UNVERIFIED)
- **What did not work:** not stated. On data size: "10 samples per class is not much taking into account exact time the bird sings is unknown."

#### Rank 6, ELM@KE (Eneldo Loza Mencia et al.) (NIPS4B proceedings ch. 7.4; Jinseok Nam comment in discussion/6383)
- **Front end:** provided MFCCs (17 coefficients per frame). Raw baseline: pad/repeat clips to max length 1288 frames (21,896 features). Unsupervised features: random 17x80 patches, normalised per coefficient along time (zero mean, unit variance); "100,000 17 × 80 patches randomly from training data and 100,000 from test data"; DAE with Gaussian noise "σ = 0.2", ReLU encoder, sigmoid decoder, "400 and 800 hidden units resulting in 800 (small) and 2000 (big)" features; features = learned detectors convolved over the clip, ReLU with polarity splitting, summed over time.
- **Model / backbone:** submitted entry = merged rankings of pairwise SVMs (modified LibSVM, "3741 LibSVM instantiation", C = 10^6, γ = 0.5, small features) and Random Decision Trees ("RDT 50000 trees", big features, k1 trees, max depth k2).
- **Head / pooling:** sum over time of convolved activations (paper Eq. 2).
- **Label handling:** pairwise decomposition (one classifier per class pair, "n(n−1)/2"), votes give a ranking, ties broken by label priors; RDT leaves hold label distributions. Dataset: "100 noise samples which are not labeled with any bird species". 10-fold CV.
- **Loss:** SVM hinge (implied by SVM; not stated); RDT none.
- **Augmentation:** DAE corruption only.
- **Training schedule:** SVM small features: training 60.18 s, predicting 19.39 s; RDT: training 13444.44 s, predicting 290.83 s (Table 1). LibSVM extension reduced memory from ">20 GB" to "less than 100 MB".
- **Pseudo-labelling / distillation / semi-supervised:** DAE trained on train and test MFCC patches (transductive unsupervised features).
- **Inference:** "only the predictions of the SVMs with γ = 0.5 and the RDTs could be merged" (ranking merge).
- **Reported effect of each technique (CV/LB):** (Table 1, columns re-assembled from pdftotext; consistent with leaderboard scores)
  - SVM C=2000 γ=10^-3 on raw MFCC: CV 0.8994.
  - SVM C=10^6 γ=0.5 small: CV 0.93883 ± 0.0180, public 0.89202, private 0.88967.
  - SVM C=10^6 γ=1 small: CV 0.93915 ± 0.0179, public 0.89130, private 0.88996.
  - RDT 50000 trees big: CV 0.93718 ± 0.0189, public 0.89129, private 0.88195.
  - SVM & RDT (submitted, ELM@KE): public 0.90104, private 0.89525 ("4th and 6th positions on the public and private leaderboard").
  - Post-competition: SVM & RDT & NN public 0.90331, private 0.89824 ("we would have been ranked 4th on both test sets"); RDT & NN 0.89903 / 0.89279; SVM & NN 0.89807 / 0.89556; SVM C=5·10^4 γ=0.1 big CV 0.94022, 0.88699 / 0.88710.
  - DAE features vs raw MFCC: "substantially improved the ranking quality ... greater than the possible improvement by any other tried approach".
- **What did not work:** joining classifiers "of the same family, which did not lead to any improvement." CV vs test gap: "an important discrepancy between the CV estimations on the training set and the test set results which cannot be explained by overfitting or differences in computing AUC".

#### Rank 8, ABIA (Dong-Hyun Lee, Jinseok Nam) (NIPS4B proceedings ch. 7.4; Jinseok Nam comment in discussion/6383)
- **Front end:** same DAE pipeline as ELM@KE, "big" 2000-dim features. Forum: "The total number of patches sampled was 200,000 on both train and test MFCCs, from which denoising autoencoders with 2000 hidden units were trained." (paper says 400/800 hidden units giving 800/2000 features after polarity split). Earlier TDNN: "spectrograms with 126 frequency bins" or Dufour MFCCs.
- **Model / backbone:** single hidden layer NN, "1,000 hidden units", ReLU hidden, sigmoid outputs (87). Earlier TDNN: "1 convolution layer and pooling layer ... followed by linear layer and rectified linear activation", multiple binary logistic outputs.
- **Head / pooling:** time-summed convolved DAE features (input side). TDNN: stochastic pooling.
- **Label handling:** binary per-label outputs with cross entropy; noise clips unlabeled. "only 11 positive training instances are available per label, on average". 10-fold CV.
- **Loss:** "cross entropy error".
- **Augmentation:** dropout (rate not stated); DAE noise σ = 0.2.
- **Training schedule:** SGD with AdaGrad, "1,000 hidden units for 50,000 epochs, which corresponds to 300,000 parameter updates, and use mini-batches of size 100". Training 5585.15 s (GPU), predicting 0.01 s (GPU).
- **Pseudo-labelling / distillation / semi-supervised:** DAE on train + test patches (unsupervised, transductive).
- **Inference:** single NN prediction (ensemble count not stated).
- **Reported effect of each technique (CV/LB):**
  - TDNN on spectrogram or MFCC: "0.86" (MFCC "a bit better").
  - DAE features + single-hidden-layer NN: "0.89"; forum "public 0.90 and private 0.89"; Table 1 CV 0.92595 ± 0.0200, public 0.89650, private 0.89374 ("5th rank on the public test set and the 8th rank on the private test set").
  - Post-hoc 3-way merge with SVM and RDT: public 0.90331, private 0.89824.
- **What did not work:** TDNN "with max pooling get stuck into apparent local minima", replaced by stochastic pooling. Deep NNs avoided due to data size (not tested, stated as reasoning).

#### Rank 10, Luca Massaron (NIPS4B proceedings ch. 7.5; comment in discussion/6383)
- **Front end:** provided MFCCs only ("entirely based on the original MFCC data, without the creation of further new features"): 17 coefficients, "frame size 11.6 ms, frame shift 3.9 ms". Transposed to Nx17; sliding windows of 3 to 20 stacked rows tried; best "15 to 20"; final 20 rows = "340 variables".
- **Model / backbone:** (a) 87 Vowpal Wabbit logistic models and 87 hinge models, "24bits hashing with 5 passes over the data. No regularization (L1/L2)"; (b) scikit-learn GradientBoostingClassifier "with 30 trees, learning rate 0.1, max depth of 10 interactions and minimum sample split of 30 cases".
- **Head / pooling:** frame-level probabilities to clip: "a moving average of 200 rows and retaining for each species the maximum probability result".
- **Label handling:** one-vs-all per species; class reweighting "so that the sum of the weight of the target species was equal to the sum of the weight of the other species". GBC training set resampled: all target-species examples plus "5% of examples available in each training MFCC matrix" (forum: oversampled co-occurring species rows). Folds: not stated.
- **Loss:** logistic "log(1+exp(-y*p))" and hinge "max(0,1-y*p)"; GBC default.
- **Augmentation:** none.
- **Training schedule:** VW 5 passes; GBC 30 trees. Hardware/time: not stated ("Submitting a few hours before the deadline").
- **Pseudo-labelling / distillation / semi-supervised:** none.
- **Inference:** logistic and hinge probabilities averaged (hinge rescaled and clipped); final = harmonic mean of linear ensemble and GBC.
- **Reported effect of each technique (CV/LB):**
  - Logistic+hinge average with 200-row moving average, max: public 0.87791, private 0.87120.
  - GBC alone: public 0.87779, private 0.87143.
  - Harmonic mean of both: public 0.89575, private 0.89041.
- **What did not work:** linear ensemble had "high recall" but lacked precision (motivating GBC). Further tuning not done.

#### Rank 11, danstowell (Dan Stowell, Mark Plumbley) (NIPS4B proceedings ch. 7.3; comment in discussion/6383; rank 11 confirmed in leaderboard json: private 0.88502, public 0.89479)
- **Front end:** "either MFCCs (13 MFCCs plus delta features) or our peak-chirplet representation". Noise reduction in the spectral step "simply by median-filtering: taking a spectral profile across time (the energy 75-percentile), subtracting this profile from the values, and keeping only the positive values." Sample rate/window: not stated. No segmentation ("we avoid any need to perform segmentation").
- **Model / backbone:** Random Forests (scikit-learn).
- **Head / pooling:** MFCC summary: mean and standard deviation (52 dims). Chirplets: "histogram of all the bigrams found in the file" over time separation (all transitions shorter than 1 s), frequency, chirp rate (up to 20,000 dims).
- **Label handling:** multilabel via RF; "We also experimented with other multilabel classifiers, but found they generally reduced performance relative to Random Forests." Folds: not stated.
- **Loss:** not stated.
- **Augmentation:** none.
- **Training schedule:** not stated.
- **Pseudo-labelling / distillation / semi-supervised:** none.
- **Inference:** not stated.
- **Reported effect of each technique (CV/LB):**
  - "we attain 89.5% on the public leaderboard and 88.5% on the held-out leaderboard."
  - Forum: "Our strongest score was obtained without using extra features - thus, our method can be summarised as noise-reduced MFCCs and random forest classifier."
  - Chirplets vs MFCC: "MFCCs outperforming the chirplet features (by only a small margin) when considered in isolation." (no number)
- **What did not work:** chirplets "did not completely generalise to the less tonal vocalisation types"; dimension reduction "unnecessary"; stacking or PCA combination did not go beyond; "structured probabilistic models for classification ... don't get such strong scores" (forum).

### Repos and papers
NIPS4B 2013 proceedings PDF (sabiod.lis-lab.fr/documents/NIPS4B2013_book.pdf): ch. 7.1 Dufour et al. (organisers' baseline), 7.2 Lasseck, 7.3 Stowell and Plumbley, 7.4 Mencia, Nam, Lee, 7.5 Massaron, 7.6 Chen, Zhao, Li. github.com/mattwescott/bird-recognition (2nd). Lasseck LifeCLEF 2014 note (ceur-ws.org/Vol-1180/CLEF2014wn-Life-Lasseck2014.pdf) says the NIPS4B method was adapted there.

---

## text-normalization-challenge-english-language (Text Normalization, English, 2017)

### Facts
- **Dates:** enabled 2017-09-05; entry and team-merger deadline 2017-11-14; "November 14, 2017 - New test set released, leaderboard reset."; final submission 2017-11-20 23:59 UTC (Timeline). Sponsor: Google's Text Normalization Research Group.
- **Teams:** 260; 279 competitors; 1,833 submissions.
- **Prize:** $25,000: "1st place - $12,000, 2nd place - $8,000, 3rd place - $5,000". Winners licence code under an OSI licence.
- **Metric (exact):** "prediction accuracy (the total percent of correct tokens). The predicted and actual string must match exactly in order to count as correct ... if the input is '145' and the predicted output is 'one forty five' but the correct output is 'one hundred forty five', this is counted as a single error." Submission `id,after` with id = `sentence_id_token_id`.
- **Data:** sentences tokenised into `before` / `after`, plus a `class` column in train only: "This column is intentionally omitted from the test set". Output conventions include `<self>` and `sil` (Description example).
- **Limits:** 5 entries per day, 2 final. Two-stage: a valid submission had to be selected in each stage (Rules, multi-stage clause). External data allowed "as allowed on the Competition Website" with an official external-data thread (Russian forum topic 39122).
- **Leakage context:** topic 39112 "Leakage?": the training data is "only a small part of" the public github.com/rwsproat/text-normalization-data set from Sproat and Jaitly (arXiv 1611.00068). Richard Sproat (host): "The training set here is a subset of the other one. The test set is, of course, different." A rank-110 competitor in topic 39485 called his early 0.9997 public score "leakage solution, worthless to you." The stage-1 **test** set leaked too: Sproat, Russian forum topic 39815 (2017-09-21): "there is a problem with the test data in that it is a subset of the data that was already released on GitHub ... due to a bug in the procedure for generating new data ... we have agreed to turn this into a Two-Stage Competition. We will produce a new test set ... completely non-overlapping with the data you've seen." and "You may continue to use the GitHub data in addition to the official training data". Will Cukierski, topic 42505 (2017-10-31): new test set on Nov 14, deadline Nov 20, "we are not requiring a model upload at the end of the first stage ... You must submit using the new test set during the last week of the competition in order to receive a ranking." So the final ranking rests on one week of submissions against a fresh test set.

### Final private LB top 10

| Rank | Team | Members | Private accuracy | Public rank (score) |
|---|---|---|---|---|
| 1 | sergey.kozub | Sergey Kozub | 0.99822 | 1 (0.99821) |
| 2 | x0x0w1 | x0x0w1 | 0.99805 | 2 (0.99821) |
| 3 | Yibing | Yibing Wu | 0.99786 | 5 (0.99779) |
| 4 | alijs | alijs | 0.99776 | 3 (0.99821) |
| 5 | flowlight | flowlight | 0.99769 | 7 (0.99768) |
| 6 | toshif | toshif | 0.99753 | 8 (0.99737) |
| 7 | Lesha u. Zubr | Alexei Mokeev, Natalia Mokeeva, Kyle Richardson | 0.99749 | 4 (0.99779) |
| 8 | Chetan Bhat | Chetan Bhat | 0.99746 | 6 (0.99768) |
| 9 | 我拿buff，谢谢 | Shujian Liu, KALE, 30CrMnSiA, zkjjj | 0.99739 | 10 (0.99653) |
| 10 | Tomohiko Itano | Tomohiko Itano | 0.99724 | 9 (0.99726) |

### All published writeups (5 writeups found)

| Rank | Team | URL | Key idea |
|---|---|---|---|
| 1 | sergey.kozub | discussion/43963 comments #247080, #247209 (in alijs's thread) | Two layers: token-only class classifier, then a context-aware classifier; output formatted per class |
| 4 | alijs | discussion/43963 (writeups/alijs-4th-place-solution) | Three layers: context statistics with confidence, regex patterns, LightGBM for ambiguous cases; one week of work |
| 19 | robertkag | discussion/44049 (writeups/robertkag-19th-place-solution); robert604.github.io | Same / single / multi replacement dictionaries plus transformations, context disambiguation |
| 21 | InfiniteWing | discussion/43901 (writeups/infinitewing-21-solution) | Public-kernel base + XGBoost class predictor (+ 4-digit DATE vs CARDINAL model) + hand normaliser per class |
| 50 | SVJ24, DataGeek | discussion/44019 (writeups/svj24-datageek-seq2seq-solution-54th-place) | Regex categories; character-level 3-layer BiLSTM encoder-decoders for numeric and letters categories |

Not found: ranks 2 (x0x0w1), 3 (Yibing), 5, 6, 8, 9, 10. Rank 7 Lesha u. Zubr published only its Russian solution. External claim: github.com/tomaarsen/TTSTextNormalization says "12th of 260 teams ... 99.590%"; the API's rank 12 is team "Qi Zhang" (0.99488), so this is UNVERIFIED (likely a different leaderboard snapshot).

### Decision log, rank 1: sergey.kozub
Only two forum comments. Most steps not stated.

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | Local CV far above LB | "I've ran local CV that resulted in 0.9990 score, the public leaderboard score was much less" |
| Hypothesis | Generalisation to unseen words is the gap | "instead of building 3rd layer (that could be validated locally) I have instead worked on better generalization (e.g. for unknown words)" |
| Experiment | Two-layer classifier | "1st is a classifier based on token only; 2nd is a context-aware classifier (i.e. checks adjacent words) and is build on top of 1st" |
| Evidence | "it adds 0.0015 to the final score." |
| Decision | Validate on LB, knowingly | "and validated on LB. This is dangerous, however, as one could easily overfit when looking just at LB score." |

### Decision log, rank 2: x0x0w1
No writeup found. All rows not stated.

### Decision log, rank 3: Yibing
No writeup found. All rows not stated.

### Other top-10 writeups
- **Rank 4, alijs.** Layer 1 statistics: "I collected statistics from training data about possible transformations for each word, taking into account also it's preceding and following words. And I calculated 'confidence' level"; layer 2: regular expressions for "dates, times, numbers, phones, URLs"; layer 3: "several LightGBM models for deciding on ambiguous cases ... like whether 'x' transforms to 'x' or 'by' and whether '-' is '-' or 'to'". Layers run in sequence. Did not work / regret: "now I see that I've missed some trivial cases ... Like that 4 digits could actually be a number not a year"; "took some decisions based on public LB (which was only 1% of data!)". Compute: started "week before the end".

### Per-writeup technique blocks (every writeup, from each team's own text)

*textnorm group source note:* Field mapping for these text competitions: "Front end" = tokenisation, input/output representation, vocabulary, context window. "Augmentation" = extra / external data. Audio-only fields (sample rate, mels, etc.) do not apply.

#### Rank 1, sergey.kozub (discussion/43963, comments #247080 and #247209 in alijs's thread; raw43963.json read in full)
- **Front end:** "1st is a classifier based on token only"; the 2nd layer "checks adjacent words" (context window size not stated). Tokenisation, vocabulary: not stated.
- **Model / backbone:** two-layer classifier cascade: "1st is a classifier based on token only; 2nd is a context-aware classifier (i.e. checks adjacent words) and is build on top of 1st". Classifier type (GBDT, NN, rules) not stated.
- **Head / pooling:** output is generated from the predicted class: "Then I just format the output string based on the class." Formatter details not stated.
- **Label handling:** not stated (presumably the provided `class` column, but not stated).
- **Loss:** not stated.
- **Augmentation:** not stated.
- **Training schedule:** not stated.
- **Pseudo-labelling / distillation / semi-supervised:** not stated.
- **Inference:** layer 2 runs on top of layer 1 output; class-based string formatting. No ensemble stated.
- **Reported effect of each technique (CV/LB):**
  - Context-aware 2nd layer: "it adds 0.0015 to the final score" (split not stated, "final score").
  - Local CV: "I've ran local CV that resulted in 0.9990 score, the public leaderboard score was much less" (public LB value not stated).
  - Final: private 0.99822, public 0.99821 (from bank LB table, not from the writeup).
- **What did not work:** no 3rd layer was built; instead "worked on better generalization (e.g. for unknown words) and validated on LB. This is dangerous, however, as one could easily overfit when looking just at LB score." No numbers.

#### Rank 4, alijs (discussion/43963, writeups/alijs-4th-place-solution)
- **Front end:** word-level; layer 1 statistics take "into account also it's preceding and following words" (context = 1 word each side). Layer 2 is regex over the raw token.
- **Model / backbone:** three sequential layers, "each with different approach and tasks":
  1. Statistical lookup: "I collected statistics from training data about possible transformations for each word, taking into account also it's preceding and following words. And I calculated 'confidence' level for each such transformation (depending on how much other alternatives were possible, what were counts of examples for each alternative, etc)." Used only "If statistical model was 'confident enough'". Handled "plain texts and common transformations like 'dr' to 'doctor'".
  2. Regular expressions for "dates, times, numbers, phones, URLs".
  3. "several LightGBM models for deciding on ambiguous cases, where 1st layer was not confident enough about solution and also 2nd layer couldn't help." Mostly "binary decisions between alternatives from 1.st layer, like whether 'x' transforms to 'x' or 'by' and whether '-' is '-' or 'to'".
- **Head / pooling:** n/a (layer cascade). LightGBM features not stated.
- **Label handling:** confidence thresholding per transformation; threshold value not stated. "each layer is run on top of previous layer's output" (comment #247047).
- **Loss:** not stated.
- **Augmentation:** not stated (training data only mentioned).
- **Training schedule:** "I started to look at this competition only week before the end". Hyperparameters not stated.
- **Pseudo-labelling / distillation / semi-supervised:** not stated.
- **Inference:** cascade layer 1 then 2 then 3. Layer 1 being context-aware "is capable to distinguish for some numeric cases better than simple regular expressions. It even managed to handle some year vs 4-digit-number, cases which I missed in general."
- **Reported effect of each technique (CV/LB):** none per layer: "I didn't check scores for each layer separately because they mainly deals with different rows and none of them individually is capable to process all entries." Final private 0.99776, public 0.99821 (bank LB table).
- **What did not work:** "I've missed some trivial cases ... Like that 4 digits could actually be a number not a year". "I also used too simple local validation and took some decisions based on public LB (which was only 1% of data!)."

#### Rank 14, Yair Beer (comment in discussion/43901; repo bitbucket.org/mrbeer/spoken_en_2017, not read)
Not in the bank's writeup list; compact block from the forum comment only.
- **Front end / model:** files "submission.py that handles the general class classifying", "word_parser.py that handled the algorithms for each class", "postfix.py for cases that were hand picked after the general classification algorithm couldn't solved". A "cnn model" for class prediction (named in InfiniteWing's question; Yair answers about its accuracy).
- **Reported effect:** class prediction accuracy "About 99.8%". "The train/eval (old test) mean errors where about 0.007/0.03".
- **What did not work:** "I had some overfitting in the numbers (deciding between cardinal, ordinal or date) and romans (deciding between cardinal and ordinal). I think it cost me a bit." Lesson: "Always have evaluation".
- Everything else: not stated.

#### Rank 19, robertkag / Robert (discussion/44049, writeups/robertkag-19th-place-solution; robert604.github.io read, same text plus code link github.com/robert604/text_normalization, code not read)
- **Front end:** token-level classification with sub-token decomposition: "each token is split up into sub-tokens. This is done by splitting the token text into words, numbers and punctuation characters etc. A maximum of 10 sub-tokens are produced for each token." Inputs: "The token index. The sub-token type index. The sub-token length index. The word2vec embedding for the token." "All categorical indexes are fed into embeddings layers in the encoder and decoder." Vocabulary size, word2vec source/dimension: not stated.
- **Model / backbone:** "an LSTM based neural net. The net uses an encoder and decoder approach with attention." PyTorch. Depth/width/params not stated.
- **Head / pooling:** class output over ~40 transformation classes. Output masking: "adding a large positive constant to the raw probabilities of the valid classes (before softmax)" so only classes valid for that token can win.
- **Label handling:** reclassing: "I categorized the dataset into about 40 classes where each class represents one type of transformation" (instead of the 16 given classes; e.g. "XXIII" has three transformations). Some new classes bypass the classifier via regex (e.g. "'19 July 1946' ... can be detected and transformed without ever being considered by the classifier"). Replacement taxonomy: "Same replace", "Single replace" (dictionary), "Multi replace" (context-chosen, e.g. 'st' to 'saint' or 'street'). Class imbalance: second model trained where "only a percentage of the tokens for the most frequent class (selected at random) have their error used in updating the weights" (percentage not stated). Validation: "20% of the data used for validation".
- **Loss:** "cross entropy loss".
- **Augmentation (extra data):** "I also made use of the publicly available data on github for creating the replacement dictionaries."
- **Training schedule:** Adam optimizers for encoder and decoder; "A batch size of 64"; "each model was trained for 10 epochs"; final models trained on the entire train set; "It took about 6 hours to train two models on a GTX1060 gpu." LR not stated.
- **Pseudo-labelling / distillation / semi-supervised:** not stated.
- **Inference:** "Ensembling sort of": "the predictions from the first model are used for 'same replacement', while predictions for all other classes are taken from the second model." Then apply the class's replacement or transformation.
- **Reported effect of each technique (CV/LB):** output-type limiting "means an increase in classification accuracy" (no number). External-data dictionaries: "This was an improvement over making the dictionaries using only the train set" (no number). No CV/LB numbers given.
- **What did not work:** "I didn't get a chance to do any fine-tuning which I think would have improved my score."

#### Rank 21, InfiniteWing (discussion/43901, writeups/infinitewing-21-solution)
- **Front end:** token-level; base is BingQing Wei's public kernel "bigdata-trick-or-treat-lb-0-9954" (a lookup baseline; its internals are not described in the writeup). Class model "similar to XGboost With Context Label Data (ACC: 99.637%)" kernel; context features not described in the writeup.
- **Model / backbone:** (1) XGBoost class predictor for test tokens; (2) "extra xgboost model to predict a 4 digit number is 'DATE' or 'CARDINAL'"; (3) hand-written normaliser per class for "MEASURE, DATE, MONEY, DECIMAL, CARDINAL, and DIGIT" (decimal2word code shown: handles "0.21 million" unit words, leading "." as "point o two one", single "0" after point as "zero"); (4) XGBoost for "binary ambiguous case such like the '-' and the ':', which have two target norm, original char and 'to'".
- **Head / pooling:** n/a.
- **Label handling:** uses the provided `class` labels for training the class predictor. Folds not stated.
- **Loss:** not stated.
- **Augmentation:** not stated.
- **Training schedule:** not stated.
- **Pseudo-labelling / distillation / semi-supervised:** not stated.
- **Inference:** kernel base, then class prediction, then per-class normaliser, then binary ambiguity model.
- **Reported effect of each technique (CV/LB):**
  - Per-class normalisers: "Each customized normalize function can reach from 98.9% to 99.7% acc." (split not stated).
  - decimal2word comment "100% acc if change".
  - Binary '-' / ':' model: "~98% precision and ~99.3% recall".
  - Base kernel name cites LB 0.9954; class-model kernel cites ACC 99.637% (both from kernel titles).
- **What did not work:** "my customized normalize function can't handle some rare case, such like Sept. 21th 2017."

#### Rank 50 (post title says "54th Place"), SVJ24 and DataGeek (discussion/44019, writeups/svj24-datageek-seq2seq-solution-54th-place)
Rank: bank/API says 50, post title says 54th (UNVERIFIED which is final).
- **Front end:** character level. "All tokens were appended with previous two tokens and the next to tokens for the seq2seq models. To keep size manageable I restricted the final character sequence size to 10 + len(before token) + 10." (context = 2 tokens each side, capped at 10 characters each side.)
- **Model / backbone:** own regex routing into categories, with per-category handling:
  - Numerical (regex "[A-Za-z0-9].[a-z]" or containing digits; covers dates, ordinal, cardinal, money, time, digit, telephone, fraction): "character level 3 layer BLSTM encode decoder model".
  - Letters (not numeric, all caps, no "AEIOUY", only alphabets, "." or space): separate character-level 3-layer BLSTM encoder-decoder.
  - Punctuation (class PUNCT except "-" and ":"): identity.
  - Clean words: 50K clean words from nltk brown corpus and Stanford treebank, minus "i", "-", ":" and "no"; identity.
  - Electronic (regex "[A-Za-z].[a-z]+"): rule-based, no model.
  - Proper nouns (regex "[A-Z][a-z]+"): seq2seq model decides "Abc" vs "a b c" vs "Abcdef".
  - Rest: another seq2seq model.
  Width, attention, params: not stated.
- **Head / pooling:** n/a (character decoder).
- **Label handling:** "Rather than using the provided class variable we created our own regex based categorization", reason: "ordinal and cardinal are not very different and the underlying patterns can be easily learnt by a single model".
- **Loss:** not stated.
- **Augmentation (extra data):** nltk brown corpus and Stanford treebank used only to build the clean-word list.
- **Training schedule:** "devoted 5-6 days only to develop the approach and train the models". Epochs, LR, optimizer, hardware: not stated.
- **Pseudo-labelling / distillation / semi-supervised:** not stated.
- **Inference:** route by regex category, apply category model or rule.
- **Reported effect of each technique (CV/LB), local CV per category:** Numerical 99.2%; Letters 98.42%; Punctuation 100%; Clean words 99.94%; Electronic (rules) 79.23%; Proper nouns 99.41%; Rest 99.21%.
- **What did not work:** under-training: "with more epochs the accuracy continued to increase". Key learning: "training on similar tokens speeds up the training compared to handling all tokens at one go."

#### Claimed rank 12, Tom Aarsen (github.com/tomaarsen/TTSTextNormalization README; paper.pdf not read) UNVERIFIED
Rank claim UNVERIFIED: README says "placing 12th out of the 260 teams" with "99.590%"; the API's rank 12 is team "Qi Zhang" (0.99488) per the bank.
- **Front end:** token-level (README: "conversions from input to output tokens").
- **Model / backbone:** "parses input tokens through a gradient boosted decision tree model, which classifies the token as one of 16 different types of tokens." Features, library: not stated in README.
- **Head / pooling:** "The token is then converted based on the predicted token type" (converter directory).
- **Reported effect:** "accuracy of **99.590%**" (split not stated).
- All other fields: not stated in README.

### Repos and papers
Sproat and Jaitly, "RNN Approaches to Text Normalization: A Challenge", arXiv 1611.00068 (the data's source paper, cited by the 2nd-place Russian writeup); github.com/rwsproat/text-normalization-data.

---

## text-normalization-challenge-russian-language (Text Normalization, Russian, 2017)

### Facts
- Same dates, prize, metric, limits and two-stage structure as English (Timeline, Prizes, Evaluation, Rules pages identical in substance).
- **Teams:** 162; 175 competitors; 872 submissions.
- **Data specifics:** transliteration rendered with a `_trans` postfix ("Julius" → "д_trans ж_trans у_trans л_trans и_trans у_trans с_trans"); "the train and test set contain a small number of duplicate sentences. These duplicates are ignored in scoring." (Data page.)
- External data: allowed per the official thread (topic 39122 "Official external data and pre-trained model thread"); the 1st and 2nd place solutions both used the full public Russian corpus (see below).

### Final private LB top 10

| Rank | Team | Members | Private accuracy | Public rank (score) |
|---|---|---|---|---|
| 1 | Lesha u. Zubr | Alexei Mokeev, Natalia Mokeeva, Kyle Richardson | 0.99464 | 1 (0.99573) |
| 2 | Dmitriy Umerenkov | Dmitriy Umerenkov | 0.99282 | 4 (0.99329) |
| 3 | Pavel Pleskov | Pavel Pleskov | 0.99269 | 5 (0.99268) |
| 4 | sergey.kozub | Sergey Kozub | 0.99240 | 8 (0.99196) |
| 5 | Dmitry Labutsky | Dmitry Labutsky | 0.99212 | 7 (0.99196) |
| 6 | AInstein | SubhojeetPramanik, Aman Hussain | 0.99212 | 3 (0.99349) |
| 7 | yuriorlov | yuriorlov | 0.99170 | 6 (0.99237) |
| 8 | thousandvoices | thousandvoices | 0.99082 | 2 (0.99512) |
| 9 | arccosmos | arccosmos | 0.99029 | 9 (0.99105) |
| 10 | vecxoz | vecxoz | 0.99012 | 10 (0.99064) |

### All published writeups (6 writeups found)

| Rank | Team | URL | Key idea |
|---|---|---|---|
| 1 | Lesha u. Zubr | github.com/amokeev/ru_norm_kaggle (README + train/translation READMEs); news ims.uni-stuttgart.de (2018-01-25) | OpenNMT (Torch) sentence-level seq2seq trained on ru_train, plus a post-processing dictionary built from training + external data |
| 2 | Dmitriy Umerenkov | discussion/43917 (writeups/dmitriy-umerenkov-2nd-place-solution-fully-convolu) | fairseq fully convolutional seq2seq (ConvS2S en-fr config), BPE, ~5M examples from the full public Russian corpus, single V100 for 17 h |
| 3 | Pavel Pleskov | discussion/44034 (writeups/pavel-pleskov-3rd-place-rule-based-system); notebook github.com/ppleskov/Text-Normalization-Challenge-Russian-Language | Statistical 5-word-context lookup + hand rules (dates, URLs, numbers via num2words) + 40-plus manual transliteration rules |
| 6 | AInstein | discussion/43926 (writeups/ainstein-6th-place-solution-differentiable-neural-) | XGBoost "needs change?" classifier, then a seq2seq built on a Differentiable Neural Computer |
| 17 | Ksenia | discussion/43912 "Sharing solutions?" | XGBoost token classes + added TRANS class, trigram seq2seq RNNs per class, number factorisation via English |
| 20 | MKKK-WeOnlySpeakChinese | discussion/43880 (writeups/mkkk-weonlyspeakchinese-n-gram-works-even-for-non-); code github.com/Shujian2015/kaggle-text-norm-ru | N-gram lookup only, by non-Russian speakers |

Also: rank 13 Daaaaaan (comment in 43912): tried to hard-code rules without ML; "this competition is about matching the competition-makers' RNN code, not creating correct russian". Not counted as a writeup.

### Decision log, rank 1: Lesha u. Zubr
Sources: github.com/amokeev/ru_norm_kaggle README, `train/README.md`, `translation/README.md`; University of Stuttgart IMS news post (2018-01-25). No Kaggle forum writeup found.

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | not stated | |
| Hypothesis | Treat it as translation | IMS news: "their solution learns normalization patterns using state-of-the-art techniques from the emerging field of neural machine translation." |
| Experiment | OpenNMT config | "hidden layer sizes for encoder and decoder: 500; number of layers in encoder and decoder : 1; embeddings size: 500; optimization: ADAM, with initial LR 0.0002; Learning rate decay of 0.7 at every epoch after epoch 9; no regularization of any kind." "the training runs for 13 epochs". Sequence length 200; separate 25,000-word source and target vocabularies. |
| Experiment | Dictionary post-processing with external data | "Generate dictionary from external data: NOTE: You need to have at least 512Gb of RAM and multiple CPUs to run this script." |
| Evidence | not stated (no CV or LB numbers in the README) | |
| Decision | Final = translation + post-process | "restored.pp.csv - postprocessed translation output, equal to the winning submission" |

Team also placed 7th in English (IMS news; matches API).

### Decision log, rank 2: Dmitriy Umerenkov
Source: topic 43917.

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | Error analysis | "The majority of errors I saw when doing error checking where due to wrong transliteration" |
| Hypothesis | Conv seq2seq + more data | "I used en-fr architecture described in https://arxiv.org/abs/1705.03122" |
| Experiment | Data and vocabulary | "I used 8 files from full Russian data set https://github.com/rwsproat/text-normalization-data including all non-self tokens and 10% of self tokens. Total size of training set was about 5M examples." "best results wen using a 20K BPE dictionary for source items, taking care not to include any digits in BPE." |
| Evidence | Data size matters (English model) | "I got score increase of 0.9875-> 0.9888 when retraining the English model from the best checkpoint with more data 3M examples - > 5.5M examples" |
| Evidence | Cross-language surprise | "after spending all the time optimizing the model on English data ... I got 0.9890 score on English data set, while the only Russian model got 0.9928." |
| Decision | Ship without post-processing | "No post-processing was used on model output." Compute: "trained for 17 hours (13 epoch) on a single Tesla V100 (AWS p3.2xlarge instance) and did not converge fully as I was running out of time." |

### Decision log, rank 3: Pavel Pleskov
Source: topic 44034.

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | Start from a public statistical baseline | "I used statistical approach proposed by @ZFTurbo at the beginning of the competition" |
| Experiment | Wider context | "Looking for 5 word sequences from the test set - 2 words before and 2 after" |
| Experiment | Transliteration attempts | "First I tried to use phonetic transliteration from nltk.corpus.cmudict ... it did not work out well. Then I tried transliterate package as a base and scored around 15% accuracy on the train set." |
| Evidence | "After adding 40+ rules manually on top of that I achieved 50% accuracy." (transliteration subset) |
| Decision | Rule system with num2words and custom endings dictionary | "Using custom dictionary for endings like '$' or 'км/ч'" |

### Other top-10 writeups
- **Rank 6, AInstein.** XGBoost layer with 2 context words each side decides "whether the word needs to be changed or not"; seq2seq on "a memory augmented neural network" (DNC) following arXiv 1611.00068 input format. Compute: "trained for 4 epochs on Tesla K80 Google Cloud GPU using the Google Free Tier". Failure: "We could not complete the hyper parameter optimization ... which is probably the reason we dropped from 3rd position in public to 6th position in private".

### Per-writeup technique blocks (every writeup, from each team's own text)

#### Rank 1, Lesha u. Zubr (github.com/amokeev/ru_norm_kaggle: README.md, train/README.md, translation/README.md, all read; no Kaggle forum writeup)
- **Front end:** sentence-level translation. Preprocessing: "sequence length is set to 200 for source and target sentences"; "two separate vocabularies are used for input and output"; "Size of the vocabularies is set to 25000 words." Test input prepared by `text2translation.py` (tokenisation scheme not described in README).
- **Model / backbone:** OpenNMT (Lua Torch) encoder-decoder: "hidden layer sizes for encoder and decoder: 500"; "number of layers in encoder and decoder : 1"; "embeddings size: 500". RNN cell type and attention: not stated.
- **Head / pooling:** n/a (seq2seq decoder).
- **Label handling:** trained on `ru_train.csv`; "the validation set uses hardcoded sentence ids to exactly repeat the winning submission content". No class handling stated.
- **Loss:** not stated (OpenNMT default; not stated in README).
- **Augmentation (extra data):** external data used only for the post-processing dictionary: "Generate dictionary from external data: NOTE: You need to have at least 512Gb of RAM and multiple CPUs to run this script." Train-data dictionary and external dictionary concatenated; "This operation is not 100% correct as it doesn't care about key duplication, but that's what I did at the time."
- **Training schedule:** "optimization: ADAM, with initial LR 0.0002"; "Learning rate decay of 0.7 at every epoch after epoch 9"; "no regularization of any kind"; "the training runs for 13 epochs"; final checkpoint "model_epoch13_1.00.t7" ("1.00 is perplexity value. It must be 1.00"). Batch, hardware, time: not stated (translation defaults to "GPU #1"; multi-GPU translation scripts exist "for reference only").
- **Pseudo-labelling / distillation / semi-supervised:** not stated.
- **Inference:** translate, convert to submission format (`restored.csv`), then `postprocess.py`: "copying missed out of the vocabulary words/values from the input" and "loading the dictionary and replacing values from it". Dictionary rule: "the dictionary contains keys, that there were never seen to have two distinct values. So the assumption is that these keys are always normalize to the same value." "restored.pp.csv - postprocessed translation output, equal to the winning submission".
- **Reported effect of each technique (CV/LB):** none in the READMEs. Final private 0.99464, public 0.99573 (bank LB table).
- **What did not work:** not stated.

#### Rank 2, Dmitriy Umerenkov (discussion/43917, writeups/dmitriy-umerenkov-2nd-place-solution-fully-convolu)
- **Front end:** "Data preparation was the same as in the reference seq2seq RNN https://arxiv.org/abs/1611.00068" (input format details not restated). BPE: "a 20K BPE dictionary for source items, taking care not to include any digits in BPE. For destination dictionary I included all tokens with frequency >2, total size of target dictionary was about 2K BPE."
- **Model / backbone:** fairseq-py fully convolutional seq2seq, "en-fr architecture described in https://arxiv.org/abs/1705.03122". Params not stated.
- **Head / pooling:** n/a.
- **Label handling:** subsampling: "including all non-self tokens and 10% of self tokens".
- **Loss:** not stated.
- **Augmentation (extra data):** "I used 8 files from full Russian data set https://github.com/rwsproat/text-normalization-data ... Total size of training set was about 5M examples."
- **Training schedule:** "trained for 17 hours (13 epoch) on a single Tesla V100 (AWS p3.2xlarge instance) and did not converge fully as I was running out of time." LR, optimizer, batch: not stated.
- **Pseudo-labelling / distillation / semi-supervised:** not stated.
- **Inference:** "No post-processing was used on model output." Single model.
- **Reported effect of each technique (CV/LB):**
  - English model, more data: "score increase of 0.9875-> 0.9888 when retraining the English model from the best checkpoint with more data 3M examples - > 5.5M examples" (split not stated).
  - English vs Russian: "I got 0.9890 score on English data set, while the only Russian model got 0.9928." (Russian 0.9928 is the private score rounded; bank private 0.99282.)
  - BPE: "best results" with 20K source BPE and no digits (no number).
- **What did not work:** English BPE tuning effort ("spending all the time optimizing the model on English data (mostly BPE dictionary experiments)") did not carry its score. Error analysis: "The majority of errors I saw when doing error checking where due to wrong transliteration".

#### Rank 3, Pavel Pleskov (discussion/44034, writeups/pavel-pleskov-3rd-place-rule-based-system; notebook github.com/ppleskov/Text-Normalization-Challenge-Russian-Language/blob/master/rus_base.ipynb, not read)
- **Front end:** word-level n-gram lookup: "Looking for 5 word sequences from the test set - 2 words before and 2 after"; "Skipping punctuation, dashes and some short words with almost disambiguous values (i.e. 'по','англ','ее')".
- **Model / backbone:** "statistical approach proposed by @ZFTurbo at the beginning of the competition" plus rules:
  - "Parsing dates in form '11 января 2017 года' or '02.10.15 г.'"
  - "Parsing URLs for 'easy' cases"
  - "Parsing numbers like '978-5-104935-25-2' and using num2words package for all other cases"
  - "Using custom dictionary for endings like '$' or 'км/ч'"
  - Transliteration: transliterate package plus "40+ rules manually".
- **Head / pooling / Loss / Training schedule / Pseudo-labelling:** not applicable or not stated.
- **Label handling:** not stated.
- **Augmentation:** not stated (no external corpus named).
- **Inference:** lookup with context, then rule parsers.
- **Reported effect of each technique (CV/LB):** transliteration: transliterate package "scored around 15% accuracy on the train set. After adding 40+ rules manually on top of that I achieved 50% accuracy." Final private 0.99269, public 0.99268 (bank LB table).
- **What did not work:** "phonetic transliteration from nltk.corpus.cmudict package and map it directly to Russian (rupabet). But due to limitations of CMU dictionary (only 134,000 words) it did not work out well." "Custom transliteration was my biggest pain."

#### Rank 6, AInstein (discussion/43926, writeups/ainstein-6th-place-solution-differentiable-neural-)
- **Front end:** layer 1 uses "a word and 2 context words to the left and right"; layer 2 "takes as input a sequence of characters, same as in the seq2seq approach of (arXiv 1611.00068) and outputs the normalized words one by one."
- **Model / backbone:** (1) XGBoost binary classifier: "classify whether the word needs to be changed or not"; (2) seq2seq with "a memory augmented neural network as its core architecture" (title: Differentiable Neural Computers). TensorFlow. Sizes not stated.
- **Head / pooling:** n/a.
- **Label handling:** only tokens classified as changed are passed to layer 2.
- **Loss:** not stated.
- **Augmentation:** not stated.
- **Training schedule:** "trained for 4 epochs on Tesla K80 Google Cloud GPU using the Google Free Tier". "We had to use the exact same parameters as specified in the original research paper."
- **Pseudo-labelling / distillation / semi-supervised:** not stated.
- **Inference:** XGBoost gate then DNC seq2seq on changed tokens.
- **Reported effect of each technique (CV/LB):** none given. Public rank 3 to private rank 6 (writeup: "dropped from 3rd position in public to 6th position in private").
- **What did not work:** "We could not complete the hyper parameter optimization for the seq2seq Layer due to unavailability of resources, which is probably the reason we dropped".

#### Rank 13, Daaaaaan (comment in discussion/43912; not counted as a writeup)
- Rules only: "I tried to see if I could hard-code the entire thing without machine-learning techniques." Claim: "this competition is about matching the competition-makers' RNN code, not creating correct russian". Hardest part: "choosing when to put a date in the nominative or genitive." No other details.

#### Rank 17, Ksenia (discussion/43912 "Sharing solutions?", writeUp=False)
- **Front end:** "Trained seq2seq RNN on trigrams (token + 2 surrounding tokens)" (one token each side). Number factorisation: "just translated numbers to english ones as english and russian factorization are very similar and trained RNNs on modified input."
- **Model / backbone:** XGBoost token classifier; seq2seq RNNs "for all classes except PUNCT and PLAIN"; "separate RNNs for ordinals, cardinals, dates and measures"; "2x128 hidden layers".
- **Head / pooling:** n/a.
- **Label handling:** "Created one additional token class TRANS for transliteration and changed PLAIN --> TRANS for transliteration tokens (using regex)".
- **Loss:** not stated.
- **Augmentation:** not stated.
- **Training schedule:** "SGD". Other params not stated: "Played with NN hyperparams, but don't have experience in this so it didn't help much."
- **Pseudo-labelling / distillation / semi-supervised:** not stated.
- **Inference / rules:** transliteration from a training-data dictionary plus "naive letter mappings based on how frequent english letter maps to particular russian letter for the tokens missing in a training data"; "static dictionaries for mapping some tokens from VERBATIM and PLAIN class and fixed rules for normalizing LETTERS, TELEPHONE and some PLAIN tokens."
- **Reported effect of each technique (CV/LB):** number factorisation "eliminated errors when NN got numbers incorrectly" (no number); "the RNN for dates had highest accuracy with compared to others and got almost all endings correctly" (no number).
- **What did not work:** neural transliteration (phonetic transcription to Russian transliteration): "mostly correct, many of them didn't exactly match the target". Hyperparameter tuning "didn't help much". "I didn't squeeze any significant improvements from my model last week."

#### Rank 20, MKKK-WeOnlySpeakChinese (discussion/43880; github.com/Shujian2015/kaggle-text-norm-ru README read, code not read)
- **Front end / model:** n-gram lookup only: "We used ngram and that's all we have". README: "./ru-final/script_v2.py (Slightly modified bigdatatrick baseline. 1-gram from training and ext)" and "./ru-final/best_v2.py (2-5 gram from training and ext)".
- **Augmentation (extra data):** README data list includes github.com/rwsproat/text-normalization-data ("ext").
- **Inference:** run "in Kaggle docker".
- **Reported effect:** none numeric. On English: "Not really. Does not as good as in Ru." Rationale: "there are a lot of error in the dataset so I believe using n-gram is good for Ru."
- All other fields: not stated. Team "all non-Russian speakers".

### Repos and papers
github.com/amokeev/ru_norm_kaggle (1st); github.com/ppleskov/Text-Normalization-Challenge-Russian-Language (3rd); github.com/Shujian2015/kaggle-text-norm-ru (20th); fairseq-py; Gehring et al. arXiv 1705.03122 (ConvS2S); Sproat and Jaitly arXiv 1611.00068.

---

## tensorflow-speech-recognition-challenge (TensorFlow Speech Recognition Challenge, 2017 to 2018)

### Facts
- **Dates:** enabled 2017-11-15; entry and team-merger deadline 2018-01-09; final submission 2018-01-16 23:59 UTC. Featured segment. Host: Google Brain (Pete Warden's Speech Commands team).
- **Teams:** 1,313; 1,591 competitors; 24,245 submissions.
- **Prize:** $25,000. "1st place - $8,000; 2nd place - $6,000; 3rd place - $3,000; Special TensorFlow Prize: $8,000" (Prizes page). Special prize model must be a frozen TF 1.4 GraphDef "below 5,000,000 bytes", input `decoded_sample_data:0` [16000,1] float + sample rate 16000, output `labels_softmax:0` [12], "Run in less than 200ms on a stock Raspberry Pi 3 ... with no overclocking" (host recommends targeting 175 ms), training code Apache-compatible.
- **Metric (exact):** "Multiclass Accuracy, which is simply the average number of observations with the correct label." Only 12 labels: `yes, no, up, down, left, right, on, off, stop, go, silence, unknown`; "The `unknown` label should be used for a command that is not one one of the first 10 labels or that is not `silence`." (Evaluation.)
- **Data:** Speech Commands v0.01: "64,727 audio files", one-second 16 kHz clips of single words in 30 folders; `_background_noise_` folder for silence; "Subject id is not provided for the test data, and you can assume that the majority of commands in the test data were from subjects not seen in train." Test: "150,000+ files ... Not all of the files are evaluated for the leaderboard score." CC BY 4.0. Request form for $500 GCP credits for the first 500 requesters (Data page).
- **Limits:** 5 entries per day. Final selections: the Rules page says "up to 2 final submissions"; the API `numScoredSubmissions` is 3 and the 4th-place writeup speaks of selecting "3 final submissions" (UNVERIFIED which applied; likely 3). External data: General Rule 7.C, no external data unless stated (no exception found on the Data/Rules pages). Test-set use: pseudo-labelling on test was allowed per host reply linked in topic 43599 ("Refer to .../discussion/44239. Yes, unsupervised learning on the test set is allowed."; that answer is a competitor's relay, UNVERIFIED from the host's own words). Manual labelling of test was not allowed: host Addison Howard quoted the winners' code-delivery obligation in topic 43667.
- **Test padding:** sjv (rank 5) in topic 44234: hand-labelling 200 test clips is "not an accurate sampling of the test distribution because they add synthetic data to prevent hand-labeling."
- **Integrity events:** topic 47614: a team "(Eureka!)" says "we were 4th place and we are removed from the LB" over a merge-rule breach (their own topic 47162: "we commit more than 275 submissions(308 submissions). The third place user (zonghua) help us to train some models"). Topic 47631: Kaggle "working to resolve an issue with the final leader board not showing all of the teams."

### Final private LB top 10

| Rank | Team | Members | Private accuracy | Public rank (score) |
|---|---|---|---|---|
| 1 | Heng-Ryan-See * good bug? * | hengck23, Ryan Sun, See-- | 0.91060 | 4 (0.90296) |
| 2 | Thomas O'Malley | Thomas O'Malley | 0.91048 | 1 (0.90789) |
| 3 | Little Boat | Little Boat (Xiaozhou Wang) | 0.91013 | 3 (0.90515) |
| 4 | high five | Giba, Alex Kharlamov, Pavel Ostyakov, Dmytro Poplavskiy, Anton M | 0.90931 | 2 (0.90625) |
| 5 | 은주니(ttagu99) & sjv | sjv, Daewoo Myoung | 0.90896 | 10 (0.90049) |
| 6 | S4 | bb, Felix Kreuk, Russ Wolfinger, bobutis, M. Oliya, adiyoss, rthompson | 0.90825 | 7 (0.90104) |
| 7 | GREAT@SHU | JihaoLiu, Jason Zhang, Zhiyong Chen, Zachary Jen | 0.90790 | 5 (0.90241) |
| 8 | VAZ | ZFTurbo, Maxim Vakhrushev, Vladimir, Alex Shvets, Alexander Radionov | 0.90649 | 11 (0.89994) |
| 9 | Gold Gazua | Sukjae Cho, Ildoo Kim | 0.90637 | 8 (0.90076) |
| 10 | but | tugstugi, YuanXu | 0.90532 | 6 (0.90241) |

Ranks 1 to 3 are separated by 0.00012 and 0.00035. Sukjae Cho (topic 47632): "minimum difference between LB scores among all ranks ... are either .00011. I guess this is one word difference." Kaggle (inversion): "if scores are identical, the first one submitted gets the higher placing."

### All published writeups (14 writeups found)

| Rank | Team | URL | Key idea |
|---|---|---|---|
| 1 | Heng-Ryan-See | discussion/47728 (writeups/heng-ryan-see-good-bug-what-i-have-learned-and-mov); pre-deadline tricks discussion/46945; See's thread discussion/45682 | ~30-model ensemble (wave, log-mel, MFCC convnets), test-set pseudo-labelling with an acceptance test; a duplicated model in the ensemble produced the winning file |
| 2 | Thomas O'Malley | discussion/47715 (writeups/thomas-o-malley-2nd-place-solution) | One time/frequency-asymmetric CNN on 120 log-mels; peak-window volume normalisation; VTLP and time-stretch; sqrt-probability averaging |
| 3 | Little Boat | discussion/47722 (writeups/little-boat-3rd-place-solution); code github.com/xiaozhouwang/tensorflow_speech_recognition_solution | 10 CNNs (ResNet, SENet, DenseNet, VGG on MFCC/mel/raw) + two semi-supervised schemes on test pseudo-labels |
| 4 | high five | discussion/47674 (writeups/high-five-our-approach-4th-place); code github.com/heyt0ny/TensorFlow-Speech-Recognition-Challenge-Solution | Many L1 CNN/RNNs on 6 front ends, speaker-grouped 10 folds, L2 boosting zoo, L3 weighted geometric mean; silence and "double words" unknown tricks |
| 5 | 은주니(ttagu99) & sjv | code only: github.com/ttagu99/speech_recognition (1D CNN, Xception, MFCC scripts) | Code only; no description found. Team-member attribution of the repo is from the repo name, UNVERIFIED |
| 7 | GREAT@SHU | discussion/47730 (writeups/great-shu-newbie-solution-best-private-score-0-909) | VGG11 on 40x98 log-mel from the TF tutorial + mixup (alpha 2) + ensemble; distilled small model |
| 9 | Gold Gazua | discussion/47618 (writeups/gold-gazua-lb-score-0-90637-approach) | 1D conv + mel VGG; listened to ~2,000 errors (640 silences, 121 mislabels found); heavy noise augmentation up to 2x the voice |
| 10 | but | discussion/48546 (writeups/but-vgg19-bn-scoring-0-89839-others-0-90), discussion/47660; code github.com/tugstugi/pytorch-speech-commands | ResNeXt / DenseNet / WideResNet single models near 0.899; mel-spectrogram mixup |
| 21 | CMSoft-PratiCanto | discussion/64373; arXiv 1808.08929; code github.com/douglas125/SpeechCmdRecognition | Conv + attention RNN for speech commands (post-competition paper) |
| 64 | AInstein | discussion/47687; code github.com/subho406/TF-Speech-Recognition-Challenge-Solution | 13-model ensemble incl. ConvLSTM and LSTM-L, background-noise and time-shift augmentation, weighted averaging + stacking |
| 94 | RossWightman | discussion/47841 | TF Slim then PyTorch, 1D models, triplet loss; "model to model" variability small vs augmentation and data handling |
| 166 | Andres Torrubia | discussion/47827 | Unmodified DeepSpeech (PyTorch) CTC model, single model 0.86044 private |
| 193 | Bai Li | discussion/47633 | VGG16 on spectrograms from GCommandPytorch + openSMILE VAD (public 0.87) |
| 247 | huschen | discussion/56074 (writeups/huschen-an-lstm-ctc-solution); code github.com/huschen/kaggle_speech_recognition | Conv-residual + backward LSTM with CTC on characters; 0.89874 private for a 5-fold average, "No test data is used in training" |

Not found: rank 6 (S4) and rank 8 (VAZ). Searched all 186 forum topics.

### Decision log, rank 1: Heng-Ryan-See
Sources: discussion/47728 (post-deadline, Heng and See sections), discussion/46945 (Heng, pre-deadline "My Tricks and Solution"), discussion/45682 (See, "Unknown unknowns"). Ryan Sun's part: not published.

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | Domain shift between train/val and LB | "For this competition, i think the main challenge is dealing with data domain shift, i.e. 'train+validation data' and 'LB data' are different. Why? the gap between validation score and LB score is large (12% to 8%)" |
| Observation | Sampling and silence matter | "if you just train with random sampling, simple cnn_trad_pool2_net gives less than 0.80 on public LB. But if you use balanced class sampling, it increases to 0.82"; "i notice the unknowns in LB data is not the same as that in train+valid set" |
| Observation (See) | Unknown unknowns | "the words 'learn', 'follow', 'backward' ... which are not part of the labeled public dataset ... 'backward' is constantly classified as 'left', 'follow' as 'off'" (45682) |
| Hypothesis | Learn from the LB set itself | "I am not familiar with speech recognition or audio processing ... So I focus on the data instead. I used the simplest approach, create train data from the LB set." |
| Experiment | Guarded pseudo-labelling | "M = model trained on T; P = subset of L, labelled by M with label noise < e.g 10%; N = model trained on T+P; Accept N if accuracy of N is better than M on both V and L" |
| Experiment | Per-class thresholds | "for silence and unknown, they are included in pseudo-label set only if confidence c>0.5. For the known classes, we use confidence c>0.8" (comment) |
| Evidence | Single models vs ensemble | "My models are weak in the range of 0.86. My teammate (@Ryan, @See) models are stronger, in the range of 0.88"; "ensemble of about 30 models"; strong models' scores are near 0 or 1 so "sometimes high score models does not improve when ensemble" |
| Evidence (failed, See) | "Fancy augmentation methods ... My validation accuracy improved for some experiments but my leaderboard scores didn't"; reversed-word extra classes: "neither my validation score not my leaderboard score improved"; cyclic LR: "the results got worse" |
| Decision | The "good bug" | "We had a bug and mistakenly used a model twice (due to typo error in code) . And this model has much higher weights than the rest. This bug is our winning submission private LB 0.91060 (public LB 0.90296)" |
| Decision (selection) | "our highest private LB is 0.91107 (public LB 0.90241) is another ensemble. It is hard to make selection given only 2 decimals are revealed at the competition." |

Special prize (See): Depthwise 1D convs on raw waveform + distillation, "predicts the correct class for 90.8% of the private leaderboard samples and runs in roughly 80ms". Compute: not stated.

### Decision log, rank 2: Thomas O'Malley
Source: discussion/47715.

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | Time and frequency differ | "I used 120 log-mel filterbanks for my best model. Given this, I thought it was important to create a model that treated time and frequency differently. Specifically, I didn't do any downsampling in the time domain until the very end." |
| Hypothesis | Volume scale hurts short words | "standardizing by average volume would be fine, but since some keywords were longer than others, very short keywords would have a low average volume even though the part of the WAV containing the actual word could be quite loud." |
| Experiment | Peak windowed volume | "I took every clip, split it into 20 to 50 chunks, and then standardized the volume of the clips so that every clip had the same max chunk volume." |
| Evidence | "When I implemented this, my LB score went from 82% to 84%"; "time stretching (which gave a boost of +1% LB)"; VTLP "increased my LB score +1%, and I saw the greatest benefit using the same VTLP factor within a batch" |
| Evidence | Single model | "I was able to get a 90.9% private LB on a single model, but wasn't able to fully benefit from ensembling" |
| Decision | Ensemble rule | "vary a few parameters from the main model and average the square roots of the models' probabilities." |

Architecture: Conv2d(64,[7,3]) → MaxPool[1,3] → Conv2d(128,[1,7]) → MaxPool[1,4] → Conv2d(256,[1,10] VALID) → Conv2d(512,[7,1]) → GlobalMaxPool in time → Dropout + FC 256. Compute: not stated.

### Decision log, rank 3: Little Boat (Xiaozhou Wang)
Source: discussion/47722 and its comments.

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | Supervised ceiling | "My best single model was only 0.87 on public LB and ensemble of them could only barely enter 0.89." |
| Hypothesis | Approximate the test distribution | "Both techniques were used with the hope that they could learn/approximate the test distribution better (instead of 'overfitting' training data distribution). First one does it on the data level and second one does it on the model level." |
| Experiment 1 | Data-level SSL | "100% of training data + 20%-35% of test data selected per epoch were used as the new training data." |
| Experiment 2 | Model-level SSL | "100% of test data were used to train a 'pretrained' model. And then the weights of the 'pretrained' model were loaded as initial weights to train the same model with only training data ... fine tuning with only one epoch was enough to 'correct' the overfitted 'pretrained' model." |
| Evidence | "The boost came from two semi supervised learning techniques." Best private 0.91084 (unselected) vs selected 0.91013. |
| Decision | Ensemble weights by hand | "I just look at the correlation of the submission probabilities of each class, and then use the difference of the model/inputs as well as model score on public LB and then decide a weight ... I might try 2 - 3 times and then settle with the weights." |

### Other top-10 writeups
- **Rank 4, high five.** Model: "VGG-like and ResNet-like" CNNs + several RNNs. Front end: FFT, MFCC, mel, chroma, tempogram, raw 16,000-dim vector. Augmentation: pitch shift, time stretch, time shift, random noise. Labels: 10 folds "by speaker_id", "generated 6000 silence files". Inference: logits (no softmax) into L2 (XGBoost, LGBM, CatBoost, NNs, RF, ET, AdaBoost, kNN), then a weighted geometric mean with weights from a constrained NN. Silence trick: lowest-confidence 10,000 test clips with mel power < 1 called silence, "~0.005"; later a semi-supervised silence model "+0.001 on private LB". Unknown trick (feels_g00d_man): a model trained on generated "double words" replaced unknown predictions ("gave 0.24 boost on private LB", as written). What did not work: "Averaging best submissions did not work"; "CV score did not correlate with public LB". Compute: "XGBoost needs ~8 hours for training 10 folds on GPU and ~14 hours on CPU while LGBM needs only 15 minutes on CPU".
- **Rank 7, GREAT@SHU.** VGG11 on 40x98 log-mel: 0.86 private; + MFCC ensemble 0.88; + mixup ("alpha is set to 2") 0.89; ensemble 0.909 best private (selected 0.90790). Distilled small model 0.90 private. Code mostly from the TF audio tutorial.
- **Rank 9, Gold Gazua.** 1D conv, 10 pooling layers, kernel 9, 256 filters; "Split train/val by person id"; listened to validation errors: "I identified 640 silences, 121 mislabels"; time-shift by noise padding to 20k samples; pitch, volume, speed "didn't help much or even harmed". Key: "adding heavy noise augmentation while keeping noise vs signal ratio doesn't exceed 2 ... boost the score a lot. Just with this augmentation, same model (resnet-like net) got public LB score .898"; found "2 days just before deadline".
- **Rank 10, but.** Single private scores: "ResNext trained with all data and with crop: 0.89886 (same as the 43-th place in LB!)"; DenseNet190 0.89486; WideResNet52-10 0.89345. "The difference between our best model and the ensemble with 30 models is only 0.00646". Mixup on mel spectrograms: "even VGG could get 0.89839".

### Open question settled: "TF Speech's leak story"
No writeup or forum topic describes a data leak. I fetched all 186 forum topics' titles and the full text of 30 (every top-10 writeup, every high-vote post-deadline topic, and the leaderboard, split, test-annotation and rule-breach threads); none contains the word "leak". What the writeups do document, and what a post can safely say:
1. **Train/LB domain shift**, not a leak: Heng's "gap between validation score and LB score is large (12% to 8%)", LB unknowns differ from train unknowns, and "unknown unknowns" like "follow" and "backward" (See).
2. **Test-set pseudo-labelling** by ranks 1, 3 and 4 (allowed: unsupervised use of the test set was permitted).
3. **Synthetic padding clips** in the test set "to prevent hand-labeling" (sjv, rank 5).
4. **The "good bug"**: a typo that double-counted one model produced the winning file.
5. **Rule breach**: team "Eureka!" removed from 4th for an illegal merge (308 submissions, help from a non-member).
Recommendation for the series: do not write a leak story for TF Speech. If the plan's memory came from the 2013 whale contests (Redux file-size and millisecond leak; first contest's file-ordering leak) or from Text Normalization (stage-1 test set = public GitHub data), use those instead; both are documented above.

### Per-writeup technique blocks (every writeup, from each team's own text)

Sources read: t47728, t46945, t45682, t47715, t47722, t47674, t47730, t47618 (+ full rank-5 comment via full.py, raw47618.json), t48546, t47660, t64373, t47687, t47841, t47827, t47633, t56074; web/tf/ (Little Boat README + solution.pdf, tugstugi README + TRAINING.md, huschen README, arXiv 1808.08929 PDF). Not readable: github.com/heyt0ny/TensorFlow-Speech-Recognition-Challenge-Solution (HTTP 404 on README and GitHub API); gh/ttagu99_speech_recognition.md is empty on disk (repo file listing read via GitHub API instead).

#### Rank 1, Heng-Ryan-See (discussion/47728 post-deadline writeup; discussion/46945 Heng pre-deadline "My Tricks and Solution"; discussion/45682 See "Unknown unknowns")
Team-level: "ensemble of about 30 models comprise of wave, log melspectrogram, mfccs"; "mostly convolution networks"; "pseudo labeling to train some of the networks (not all)". Ryan Sun's part: not published.

- **Front end:**
  - Heng: "raw wave form (1d), logmelspectrum (2d), mfcc (2d), or mixture of these"; "logmelspectrum (2d) is better than mfcc"; spectrogram input "the same size (40x101) used in the tensorflow tutorial" (author reply, 46945). Later: "1d wave input actually works!" (47728). Sample rate, window/hop, fmin/fmax: not stated.
  - See: started from the TF audio tutorial; "experiments using raw waveforms, spectrograms and log mel features as input"; "similar results using log mel and raw waveform (86%-87%) and used the waveform data for most experiments".
- **Model / backbone:**
  - Heng: "simple vgg-like, resnet-like net can get about 0.85 to 0.87 (plain single model, no test-augmentation)"; baseline "cnn_trad_pool2_net + mfcc" from the paper gives "LB of around 0.82 and 0.83" with correct sampling. Own models "weak in the range of 0.86".
  - See: Keras models built on the TF `input_data.py` AudioProcessor wrapped in a generator for `fit_generator`; teammates' (Ryan, See) models "stronger, in the range of 0.88". Specific architectures for the main ensemble: not stated.
  - See special-prize (Raspberry Pi) model: "an architecture that uses Depthwise1D convolutions on the raw waveform"; size budget "smaller than 5.000.000 bytes ... roughly 1.250.000 weight parameters"; latency target "less than 175ms per sample on a stock Raspberry Pi 3"; trained by "model distillation" (Hinton, arXiv 1503.02531); "predicts the correct class for 90.8% of the private leaderboard samples and runs in roughly 80ms". Exact depth/width: not stated.
  - Heng on the special prize: ensemble of teachers then "knowledge distillation" to a low-complexity student; "my best single model made from knowledge distillation has LB 0.88 (same as the ensemble)" (46945).
- **Head / pooling:** not stated.
- **Label handling:**
  - Heng: "There are 10 class and 2 background class 'silence' and 'unknown'. Note that there are no 'silence' train samples and 'unknown' train samples is not exactly the same as that of LB set." "If you can generate correct 'silence' and 'unknown' train data, you should get good results (e.g. single model in the range of 0.87 to 0.88)."
  - Heng: balanced class sampling: random sampling "gives less than 0.80 on public LB ... balanced class sampling, it increases to 0.82" (cnn_trad_pool2_net).
  - Heng: probe LB silence/unknown by pseudo-labelling the LB, sampling at different predicted probabilities and listening ("how does LB silence sounds like? what are the missing LB unknown from the train").
  - Validation: "the standard validation split from the tensorflow hash method"; validation accuracy "0.95 to 0.97, validation loss of 0.18 to 0.13". Folds: not stated.
  - See: known unknowns ("cat", "bird") trained as their own classes and mapped to "unknown" at submission (45682); unknown unknowns ("learn", "follow", "backward") remain the hard case.
- **Loss:** not stated.
- **Augmentation:**
  - Heng: "try wave + reflected wave (train separately and test separately)"; flips "left-right, up-down".
  - See: TTA-style volume and time-stretch; training-time "fancy" variants listed under what did not work. Training augmentation parameters: not stated.
- **Training schedule:** See: TF tutorial baseline improved "by just adding momentum to the plain SGD solver (82-83% on the leaderboard)". Epochs, LR, batch, hardware, time: not stated.
- **Pseudo-labelling / distillation / semi-supervised:**
  - Heng (46945, early): pseudo-label LB samples for the two background classes, "I choose those high confidence ones (e.g. >0.95) and add them to my train set"; "deep learning can accommodate 10 to 20% label noise if your data is large enough".
  - Heng (47728, guarded loop): "let T = train set, V= validation set, L = LB set; M = model trained on T; P = subset of L, labelled by M with label noise < e.g 10%; N = model trained on T+P; Accept N if accuracy of N is better than M on both V and L". Thresholds varied "(e.g. by different threshold like 5%,15%,20% etc ...) until you pass the acceptance test"; "different thresholds for different classes (silence, unknowns, knowns)".
  - Heng (comment reply, 47728): "for silence and unknown, they are included in pseudo-label set only if confidence c>0.5. For the known classes, we use confidence c>0.8. These values are different training new models to improve diversity."
  - Heng (46945): co-training idea: "Create two representation views ... view1=wave(1d) and view2=mfcc (2d) ... use view1 to pedsuo-label and view-2 to train new model."
  - See: pseudo-labels chosen by "a.) my three best models agree" (early) or "b.) using a probability threshold ... Typically, using pseudo_threshold=0.6"; planned schedule (first 5 epochs pseudo only, then mix in train) not run: "I kept a fixed ratio of training and pseudo data".
  - Distillation: special-prize model (See) and Heng's 0.88 distilled single model (above).
- **Inference:**
  - Heng: "ensemble_prob = SUM { model_prob^0.5 }. You can other fator like ^0.4, ^0.3 .... in the extreme case ^0 , i.e majority voting"; TTA "cropping, stretch amplitude, etc"; reflected wave tested separately.
  - See TTA: "time-shifting, increase/decrease the volume and time-stretching using librosa.effects.time_stretch", average probabilities.
  - Final file: "We had a bug and mistakenly used a model twice (due to typo error in code) . And this model has much higher weights than the rest. This bug is our winning submission private LB 0.91060 (public LB 0.90296)". Runtime: not stated (special-prize model "roughly 80ms").
- **Reported effect of each technique (CV/LB):**
  - Balanced class sampling: <0.80 to 0.82 public LB (cnn_trad_pool2_net).
  - Correct silence/unknown sampling: cnn_trad_pool2_net + mfcc ~0.82 to 0.83 LB; single model 0.87 to 0.88 LB if silence/unknown generated correctly.
  - Ensembling ~10 models of 0.85 to 0.86 gives 0.87 (Heng, LB).
  - Validation-to-LB gap: "large (12% to 8%)".
  - Momentum SGD on tutorial: 82-83% LB (See).
  - Log mel vs raw waveform: both 86%-87% (See).
  - Distilled Pi model: 90.8% private, ~80 ms (See). Heng distilled single: LB 0.88.
  - Winning file (bugged double-weighted model): private 0.91060 / public 0.90296; best unselected ensemble private 0.91107 / public 0.90241.
- **What did not work:**
  - See: flipping (`* -1.0`), independent foreground/background volume and a separate silence volume range: "My validation accuracy improved for some experiments but my leaderboard scores didn't."
  - See: predicting unknown unknowns: "I didn't find a good way to consistently predict these words"; softmax thresholding "didn't work" (45682); open-set paper code not tried due to dependencies.
  - See: reversed-word extra classes (bird -> drib): "neither my validation score not my leaderboard score improved."
  - See: cyclic LR: "the results got worse".
  - Heng: strong (LB 0.88) models often fail to improve the ensemble, scores "mostly very near to 1 or zero".

#### Rank 2, Thomas O'Malley (discussion/47715; author comments in 47660 and 45682)
- **Front end:** "120 log-mel filterbanks for my best model"; time as first dimension, frequency second. VTLP applied "when creating the weight matrix to convert a spectrogram into log mels". Volume standardisation: "split it into 20 to 50 chunks, and then standardized the volume of the clips so that every clip had the same max chunk volume." Sample rate, window/hop, n_fft: not stated.
- **Model / backbone:** "1) Conv2d(64, [7,3])" ("denoising"), "2) MaxPool([1,3])" ("back down to the standard 40 frequency features"), "3) Conv2d(128, [1,7])", "4) MaxPool([1,4])", "5) Conv2d(256 [1,10], padding="VALID")" (compresses frequency entirely, "phoneme-level features"), "6) Conv2d(512,[7,1])"; "I didn't do any downsampling in the time domain until the very end." Params, pretrained: not stated.
- **Head / pooling:** "7) GlobalMaxPool in time"; "8) Dropout + Fully Connected 256".
- **Label handling:** "regular 12-class final layer with a random sampling of the 'known unknowns' for the unknown label" (45682 comment). Silence handling, folds: not stated.
- **Loss:** not stated.
- **Augmentation:** time stretching (parameters not stated); VTLP per the Jaitly/Hinton paper, "the greatest benefit using the same VTLP factor within a batch" (citing arXiv 1707.00722); peak-windowed volume standardisation (above).
- **Training schedule:** not stated.
- **Pseudo-labelling / distillation / semi-supervised:** none stated.
- **Inference:** "vary a few parameters from the main model and average the square roots of the models' probabilities." Ensemble size: not stated.
- **Reported effect of each technique (CV/LB):**
  - Peak windowed volume: "my LB score went from 82% to 84%".
  - Time stretching: "+1% LB".
  - VTLP: "+1%" LB.
  - Single model: "90.9% private LB" (and "90.2% on public LB", 47660 comment). Final private 0.91048.
- **What did not work:** Open-set recognition paper's first algorithm for unknown unknowns: "tried a couple different thresholds but all of my attempts actually lowered my LB score" (45682). Mixup from a blog: "only valid for two-class classification ... I didn't see an improvement" (47730 comment). Ensembling: "wasn't able to fully benefit from ensembling".

#### Rank 3, Little Boat (discussion/47722; author comments in 47722 and 47660; github README + solution.pdf)
- **Front end:** "mfcc with n_mel = 40", "mel spectrogram with n_mel = 40", "raw input"; "Clips were padded/chopped to length 16000"; 2D inputs "reshaped to 128 * 128". Comment (47660): "I used 40x110 mel-spectrum by default and didn't tune it." Window/hop, fmin/fmax: not stated.
- **Model / backbone:** "10 main models": "Resnet with 9 layers on mfcc and mel"; "Senet18 on mfcc and mel"; "Densenet121 on mfcc and mel"; "VGG (with GlobalMaxPooling+GlobalAveragePooling in the end) on mfcc and mel"; same VGG "on raw input"; "VGG (with fully connected layers in the end) on mel where it only convs along the time axis". PyTorch 0.3.0. Pretrained: not stated.
- **Head / pooling:** GMP+GAP (VGG variants); FC head (time-axis VGG). Others not stated.
- **Label handling:** "Silence clips were created by randomly chopping from background noise. Up to 3 background noise sounds were randomly mixed and the scale could go up to 200%." "Unknown clips were subsampled to 20%." Folds: not stated (bagging mentioned).
- **Loss:** not stated.
- **Augmentation (solution.pdf):** "Each Clip was uniformly scaled within 75% - 125%"; "Up to 2 noise sounds were mixed in clips with probability 10% or 30%"; "Noise can scale up to 150% when it is mixed in word clips"; "Random time shift between 0.8 - 1.2".
- **Training schedule:** "one GTX 1080, and GCE P100, and in the last week of the competition, I had access to 4 Titan pascal"; "With no bagging, the training should be finished in one week with 1 GTX 1080ti. So if bagging number is set to 4, that means 4 weeks of 1080ti training." Epochs, LR, optimizer, batch: not stated. Pipeline: train.py, base_average.py, semi_train.py, finetune_train.py, final_average.py.
- **Pseudo-labelling / distillation / semi-supervised:** "Weighted average of previously trained 10 models was used as the 'ground truth' labels for test data."
  - Data level: "100% of training data + 20%-35% of test data selected per epoch were used as the new training data. Resnet (mfcc and mel), Senet (mfcc and mel) and VGG (mel and raw) were trained this way."
  - Model level: "100% of test data were used to train a 'pretrained' model. And then the weights of the 'pretrained' model were loaded as initial weights to train the same model with only training data ... fine tuning with only one epoch was enough to 'correct' the overfitted 'pretrained' model." Author clarification: "say, you have a model that scores 0.89 on LB. You take the submission of that model, and use that as the labels for test data ... You train your pretrained model with only test data."
- **Inference:** "The final submission was just a weighted average of all these models." Weights by hand: "I just look at the correlation of the submission probabilities of each class, and then use the difference of the model/inputs as well as model score on public LB and then decide a weight ... I might try 2 - 3 times and then settle with the weights." Example formula quoted by a commenter from the code: "(vgg1d_raw.as_matrix() * 0.75 + vgg1d_mel.as_matrix() * 0.25) * 0.4". TTA: not stated.
- **Reported effect of each technique (CV/LB):**
  - Single model: "only 0.87 on public LB and ensemble of them could only barely enter 0.89" (writeup); "without bagging ... 0.87 on public LB and 0.88 on private LB. Bagging it 5 times could lead to 0.88/0.89" (47660 comment).
  - Base models "around 0.87 - 0.88", weighted average "0.89-0.90" (solution.pdf).
  - SSL: "Each technique could boost a model that previously only scored 0.87 to above 0.90."
  - Best private 0.91084 (unselected) vs selected 0.91013.
- **What did not work:** not stated.

#### Rank 4, high five (discussion/47674, Pavel Ostyakov, with feels_g00d_man's section; github heyt0ny README not read, HTTP 404)
- **Front end:** "FFT", "MFCC", "Mel spectogram", "Chroma fft", "Tempogram", "Raw 16000-dimensional vector". feels_g00d_man: "only spectrograms". Parameters: not stated.
- **Model / backbone:** "Almost all of my models have VGG-like and ResNet-like architecture. I just used different number of layers and different number of filters"; "several RNNs to increase diversity". feels_g00d_man: "around 10 models on all 31 classes".
- **Head / pooling:** not stated. L1 outputs used without softmax: "I did not apply softmax at the outputs to keep more information about predictions."
- **Label handling:** "splitted train dataset on 10 folds by speaker_id"; "generated 6000 silence files using background noise files"; "CNNs were trained using disbalanced dataset"; L2 xgboost "on class-balanced data". feels_g00d_man: 31 classes, 5 folds.
- **Loss:** not stated.
- **Augmentation:** "Pitch shift", "Time stretch", "Time shift", "Random noise" (parameters not stated). feels_g00d_man: TTA.
- **Training schedule:** Pavel joined "three weeks ago"; "1,5 weeks I was training different neural networks". L2: "XGBoost needs ~8 hours for training 10 folds on GPU and ~14 hours on CPU while LGBM needs only 15 minutes on CPU!" LR/optimizer/batch: not stated.
- **Pseudo-labelling / distillation / semi-supervised:** silence/no-silence model "trained using semi-supervised approach". Otherwise not stated.
- **Inference:**
  - Stack: all L1 out-of-fold predictions in "one big csv file" into L2: "XGBoost, LGBM, Catboost, Simple neural networks, Random forest, Extra trees, Adaboost, kNN, etc."; L3 = "weighted geometric mean of L2 models", weights from "a simple neural network with custom regularizer (all weights >= 0 and the sum of weights is equal to 1)".
  - Silence trick: sort test by max probability, "select top K samples with the lowest confidence (I used K=10000) and compute power_level = np.max(librosa.feature.melspectrogram). Then, let's interpret all selected samples with power_level < L (I used L=1) as silence."
  - Unknown trick (feels_g00d_man): "trained separate model for unknown unknowns by generating 'double words' and we replaced unknown unknowns from this model in our final ensembles".
  - Final 3 selections: "the best submit based on public LB, mode blend of 16 different submissions and one submit with a large number of unknowns in predictions. Our best public submit is our best private as well."
- **Reported effect of each technique (CV/LB):**
  - Pavel solo L1 + xgboost: "#11 place" (LB, split not stated).
  - Silence trick: "increase LB score on ~0.005".
  - Semi-supervised silence model replacing it: "+0.001 on private LB".
  - Double-words unknown model: "that gave 0.24 boost on private LB" (as written; 0.24 is implausible as accuracy, likely a typo for a smaller number, UNVERIFIED).
- **What did not work:** "Averaging best submissions did not work and did not improve our place at leaderboard." "CV score did not correlate with public LB. Usually, increasing CV score was leading to decreasing LB score."

#### Rank 5, 은주니(ttagu99) & sjv (code only: github.com/ttagu99/speech_recognition; plus Daewoo Myoung's comment in discussion/47618)
- Code only, no writeup. README: none (gh/ttagu99_speech_recognition.md empty; repo has no README). Repo files (GitHub API listing): `autoencoder_learning.py`, `ensemble_csv.py`, `make_sub_test.py`, `simple_1d.py`, `speech_1d_testground_sep.py`, `speech_combi.py`, `speech_rec_1dcnn.py`, `speech_rec_mfcc.py`, `speech_recognition.py`, `speech_xception.py`. File names suggest 1D CNN, MFCC, Xception, combined-input and autoencoder experiments plus CSV ensembling; contents not read, UNVERIFIED. Attribution of the repo to team member Daewoo Myoung is from the username and Sukjae Cho's thanks to "@ttagu99", UNVERIFIED.
- **Front end (comment):** raw waveform `Input(shape = (16000,1))` followed by BatchNormalization.
- **Model / backbone (comment, two 1D models):**
  - "Private LB 0.87571": 9 stages, filters `init_filter_num*(2 ** i)` with init 8, kernel 3 'same'; each stage one conv + 12 residual conv blocks (`for j in range(2,14)`); downsample by adding MaxPooling1D(2) and AvgPool1D(2) outputs; concatenated max/avg skip fed into next stage; then Conv1D(1024, 1).
  - "Private LB 0.87513": 9 stages of two Conv1D(8*2^i, 3)+BN+ReLU then MaxPooling1D(2); Conv1D(1024, 1).
- **Head / pooling:** `GlobalMaxPool1D()` "#only g max", Dense(1024, relu), Dropout(0.2), softmax over labels.
- **Label handling, loss, augmentation, schedule, pseudo-labelling, inference:** not stated. Note "1d cnn submission files are deleted due to system problems", so the author's individual scores beyond those two were unknown.
- **Reported effect:** the two 1D models: private 0.87571 and 0.87513. Team final private 0.90896.
- **What did not work:** not stated. (Team member sjv elsewhere, topic 44234, on test padding: see bank facts; not a technique.)

#### Rank 7, GREAT@SHU (discussion/47730, JihaoLiu; author comments)
- **Front end:** "40 * 98 log mel spectrogram"; "log mel + mfcc" ensemble; code "comes from Google tutorial mostly"; log-mel feature from discussion/45362. Other params: not stated (a commenter asked whether 40 is time or frequency, unanswered).
- **Model / backbone:** "vgg11"; distilled "smaller model" (architecture not stated).
- **Head / pooling:** not stated.
- **Label handling:** not stated (TF tutorial pipeline implied, UNVERIFIED).
- **Loss:** not stated (mixup gives soft targets).
- **Augmentation:** mixup on waveforms ("In mixup code, you're just adding two waves file with weight?" "Yes."): `weight = np.random.beta(alpha, alpha, batch_size)`, mixes x and y with a permuted batch; "alpha is set to 2"; "I tried 2, 4, 6. And '2' works best." Before mixup: "data augmentation, which is the same as the tutorial" (lines 67-78 of a paste, not read).
- **Training schedule:** not stated.
- **Pseudo-labelling / distillation / semi-supervised:** "knowledge distillation to train a smaller model" (code: github.com/chengshengchan/model_compression).
- **Inference:** ensemble; mixup and non-mixup models must be weighted, not averaged: "C=0.5*B + A ... 0.5 works well for my model" because "after mixup, the score of each class will be slower".
- **Reported effect of each technique (CV/LB):**
  - VGG11 on log mel: "0.86 private LB".
  - + log mel and mfcc ensemble: "0.88 private LB".
  - + mixup: "0.89 private LB"; after ensemble "0.909 private LB" (best private 0.90908; selected 0.90790).
  - Distilled small model: "0.90 private LB, which runs very fast".
- **What did not work:** not stated (alpha 4 and 6 worse than 2, no numbers).

#### Rank 9, Gold Gazua (discussion/47618, Sukjae Cho)
- **Front end:** Sukjae: raw waveform 1D, padded to 20k samples (see augmentation). Ildoo Kim: "high resolution mel spectrograms" (params not stated).
- **Model / backbone:** "1D conv net with 10 pooling layer, used kernel size 9, filter count 256 for first layer. Almost similar to ttagu99's"; Ildoo: "VGG like network"; later "resnet-like net". "1D model also can get better score also once I add more capacity".
- **Head / pooling:** "replaced GAP+GMP to GMP and just used single FC with no dropout"; comment: "better result with BatchNormalization instead of Dropout at FC layer."
- **Label handling:** "Split train/val by person id, and train/predict on all 10 folds." Listened to ~2000 mis-predicted validation samples: "I identified 640 silences, 121 mislabels." Silences concatenated with noise into one wav for sampling.
- **Loss:** not stated.
- **Augmentation:**
  - Time shift: "randomly padded samples front & back with random noise and increased PCM sample count to 20k".
  - Noise: "Added up to x.5 noise" (early); final "heavy noise augmentation while keeping noise vs signal ratio doesn't exceed 2 (yes, noise can be twice louder than voice)".
  - "pitch, volume, speed ... didn't help much or even harmed".
- **Training schedule:** not stated.
- **Pseudo-labelling / distillation / semi-supervised:** none stated.
- **Inference:** "5 model ensembles"; final "trained a few more models and ensembled blindly even without checking individual scores". Weights: not stated.
- **Reported effect of each technique (CV/LB):**
  - 1D conv approach: "LB score of .87".
  - After merge: ".88 with single model, .893 with 5 model ensembles".
  - Heavy noise (SNR floor at noise 2x voice): resnet-like single "public LB score .898".
  - Time-shift padding: "helped somewhat" (no number); x.5 noise "improved LB little bit".
  - Final private 0.90637.
- **What did not work:** pitch/volume/speed augmentation; "Tried some 2D Conv approach but didn't work well" (solo); original 1D model "didn't work well after adding heavy noise" until capacity was added.

#### Rank 10, but (discussion/48546 + discussion/47660, tugstugi; github tugstugi/pytorch-speech-commands README + TRAINING.md)
- **Front end:** 47660: "All our good models use 40x32 mel-spectrum which is quite similar to CIFAR 10 problems." README: "`1x32x32` mel-spectrogram as network input" (README vs forum dimension differ, 40x32 vs 32x32). "faster audio data augmentation on STFT". "crop" variant at test (and training, "trained ... with crop"); crop details not stated.
- **Model / backbone:** best CIFAR10 networks with conv2d "as is": ResNeXt29 8x64, DenseNet-BC (L=190, k=40), WRN-28-10, WRN-28-10-dropout, WRN-52-10, DPN92, ResNet32, VGG19 BN. No pretraining stated.
- **Head / pooling:** standard CIFAR heads (not stated).
- **Label handling:** variants "trained with all data", "on train+valid", "on train+test" (WideResNet52-10 "on train+test with crop", how test was labelled not stated, UNVERIFIED).
- **Loss:** not stated.
- **Augmentation:** STFT-domain augmentation (types not stated in README); mixup on mel spectrograms ("a naive mixup mixing the mel-spectograms", post-competition retrain per README).
- **Training schedule (TRAINING.md):** "sgd using ReduceLROnPlateau for 70 epochs"; `--learning-rate=0.01 --lr-scheduler-patience=5 --max-epochs=70 --batch-size=96`; epoch time e.g. VGG19 BN "1m25s", WRN-52-10 "3m55s" (GPU not stated). "Earlier stopping the train process will sometimes produce a better score in Kaggle."
- **Pseudo-labelling / distillation / semi-supervised:** not stated (train+test variant, UNVERIFIED).
- **Inference:** ensemble of 30 models; crop TTA variant. Weights: not stated.
- **Reported effect of each technique (CV/LB):** (private LB unless noted)
  - Forum single models: "ResNext trained with all data and with crop: 0.89886 (same as the 43-th place in LB!)"; "RexNext trained on train+valid with crop: 0.89686"; "without crop: 0.89533"; "Densenet190 with all data and with crop: 0.89486"; "Densenet190 on train+valid with crop: 0.89416"; "WideResNet52-10 on train+test with crop: 0.89345".
  - Ensemble gain: "The difference between our best model and the ensemble with 30 models is only 0.00646 (private score)."
  - README (no crop / crop): VGG19 BN 0.87454 / 0.88030; ResNet32 0.87078 / 0.87419; WRN-28-10 0.88546 / 0.88699; WRN-28-10-dropout 0.89580 / 0.89568; WRN-52-10 0.88159 / 0.88323 ("another trained model has 97.52%/0.89322"); ResNext29 8x64 0.89533 / 0.89733 ("our best model during competition"); DPN92 0.89075 / 0.89286; DenseNet-BC L=100 k=12 0.88946 / 0.89134; DenseNet-BC L=190 k=40 0.89369 / 0.89521. Speech Commands test-split accuracy 96.18% to 98.04%.
  - Mixup (post-competition): VGG19 BN 0.89521 / 0.89839 ("even VGG could get 0.89839"); WRN-52-10 0.90273 / 0.90355 ("same score as the 16-th place in Kaggle"). Forum: "Other models could reach at least 0.90%" (as written).
- **What did not work:** "PreAct-ResNets and DPN92 are failed. They got only 87% public LB" (forum; README later lists DPN92 at 0.89075 private). Ensembling: "failed to ensemble".

#### Rank 21, CMSoft-PratiCanto (discussion/64373, Douglas125; arXiv 1808.08929 PDF read; code github.com/douglas125/SpeechCmdRecognition not read)
- Post-competition paper, not the competition submission; the writeup itself is only links.
- **Front end:** raw WAV ~16 kHz, mel spectrogram via non-trainable kapre layers: "80-band mel scale, 1024 discrete Fourier transform points and hop size of 128 points".
- **Model / backbone:** convolutions "only in the time dimension" on the mel spectrogram, then "two bidirectional long short term memory" layers; "only 202K trainable parameters".
- **Head / pooling:** attention: "the middle vector of the LSTM output" projected by a dense layer as query; weighted average of LSTM outputs into "3 fully connected layers" (64 and 32 relu, softmax output).
- **Label handling:** tasks of 20 commands + unknown, 12 commands, 35 words, left-right (V1, V2). Silence handling: not stated.
- **Loss:** not stated.
- **Augmentation:** not stated.
- **Training schedule:** "maximum of 40 epochs", best-val checkpoint, early stop after "10 consecutive epochs"; "adam ... initial learning rate of 0.001 and decay of 0.4 every 10 epochs"; batch 64; "approximately 180 s (V2) and 100 s (V1)" per epoch on "a Tesla K80 GPU"; std of accuracy "0.2%".
- **Pseudo-labelling / distillation / semi-supervised:** none.
- **Inference:** single model; attention weights visualised.
- **Reported effect of each technique (CV/LB):** dataset test split, not Kaggle LB: 12-command V1 "95.6" % (202K params) vs res15 95.8 (238K), DS-CNN 95.4 (498K), ConvNet on raw WAV 89.4 (700K); V2 12-command 96.9; 20-cmd 94.1% (V1) and 94.5% (V2); 35-word V2 93.9%. Kaggle score: not stated (team rank 21).
- **What did not work:** not stated.

#### Rank 64, AInstein (discussion/47687, SubhojeetPramanik; code github.com/subho406/TF-Speech-Recognition-Challenge-Solution not read)
- **Front end:** "MFCC and Audio spectrogram" (params not stated).
- **Model / backbone:** 13 models from: "A variant of Convolutional LSTM" (arXiv 1610.00277), "LSTM-L", "C-RNN", "GRU-L" (arXiv 1711.07128), "Resnet". TensorFlow 1.4.
- **Head / pooling, loss:** not stated.
- **Label handling:** not stated. "No external dataset was used."
- **Augmentation:** "randomly sampled background noise and time shifting".
- **Training schedule:** not stated (Google free credits used).
- **Pseudo-labelling:** each model "retrained on a combination of the train set and psuedo labelled test set (only predictions with 95%+ confidence were used)".
- **Inference:** "weighted averaging and stacking"; "weighted averaging worked better than stacking using linear regression on private leaderboard."
- **Reported effect:** no numbers stated.
- **What did not work:** stacking via linear regression (worse than weighted average on private, no number).

#### Rank 94, RossWightman (discussion/47841; code github.com/rwightman/tensorflow-speech_commands and rwightman/pytorch-commands, not read)
- **Front end:** TF phase: TF speech commands codebase, MFCC 2D and 1D (raw) models; PyTorch phase: "librosa based data augmentation pipeline". Params: not stated.
- **Model / backbone:** TF Slim models incl. "1D convolution models", "'conv1d_basic3' generally doing almost as well as the 2D mfcc models"; later PyTorch vision-competition codebases (architectures not stated).
- **Head / pooling:** not stated.
- **Label handling:** "manual silence class boosting".
- **Loss:** cross-entropy implied (UNVERIFIED); Triplet Loss attempted as "the 'proper' answer to the unknown class".
- **Augmentation:** librosa-based pipeline (types not stated).
- **Training schedule, pseudo-labelling:** not stated.
- **Inference:** "basic ensembling".
- **Reported effect:** TF typical "0.82-0.84 on the public LB, with one or two instances hitting 0.85 and low 0.86 (hard to reproduce)"; PyTorch "0.85-0.87 after some manual silence class boosting, and 0.89 after basic ensembling" (LB split not stated). Observation: "there wasn't a huge variability from model to model, augmentation, dataset handling, and training hyperparams had had bigger impact."
- **What did not work:** Triplet Loss: "I have yet to make the Triplet Loss converge".

#### Rank 166, Andres Torrubia (discussion/47827, post-deadline experiment)
- **Front end:** deepspeech.pytorch default (not stated).
- **Model / backbone:** "plain Deepspeech w/o any code changes" (SeanNaren/deepspeech.pytorch), `--rnn_type gru`.
- **Head / pooling:** CTC over letters ("detect tokens (letters) instead of a the 10-12 label classification").
- **Label handling:** transcripts are the label word, "^" for silence; removed `bad_samples.txt`.
- **Loss:** CTC.
- **Augmentation:** `--augment` flag (contents not stated).
- **Training schedule:** `--batch_size 512 --epochs 200`, 2 GPUs (`CUDA_VISIBLE_DEVICES='0,1'`), `--num_workers 31`; "a 1-day experiment w/o any tuning".
- **Pseudo-labelling:** none.
- **Inference:** beam decoder with a self-built LM `text.binary` built "by looking at the output of the greedy decoder".
- **Reported effect:** "one single model with almost no tuning achieves 0.86044 private LB". Commenter Soonhwan Kwon (rank 76): Deep Speech 2 "can reach to the 0.87".
- **What did not work:** (linked topic 47645: confidence-based ensemble weighting "didn't work", not read).

#### Rank 193, Bai Li (discussion/47633)
- **Front end:** spectrogram via LibROSA from GCommandPytorch (params not stated).
- **Model / backbone:** "VGG16" from GCommandPytorch (Yossi Adi).
- **Head / pooling, loss:** not stated.
- **Label handling:** silence via VAD: first max-abs amplitude threshold, then openSMILE LSTM VAD ("every 0.05 seconds, it outputs a probability that someone is talking") combined with VGG16. Unknown handling: not stated. "Took 100% of the data for training and used the public LB for validation".
- **Augmentation:** not stated.
- **Training schedule:** "Each epoch took about 10 minutes on a GPU, and the whole model takes about 2 hours to train"; "Adam didn't produce good results, and SGD with momentum worked better."
- **Pseudo-labelling:** none.
- **Inference:** "ensemble 3 versions of the same neural network ... different randomly initialized weights and took a majority vote".
- **Reported effect (LB):** max-abs silence + VGG16 "0.78"; + openSMILE VAD "0.81"; hyperparameter tuning "0.85"; 100% data "0.86"; 3-seed majority vote "0.87". Base CNN "about 95% validation accuracy".
- **What did not work:** Adam (no number); amplitude-threshold silence "crude".

#### Rank 247, huschen (discussion/56074; github huschen/kaggle_speech_recognition README)
- **Front end:** "filter bank spectrograms" (params not stated).
- **Model / backbone:** "Convolution Residual, backward LSTM network"; CNN layers then LSTM "encoder-decoder"; FC layers "compresses the representations". TensorFlow 1.4/1.7.
- **Head / pooling:** CTC character outputs; setting "the CTC sequence length to be 1" turns it into a word model.
- **Label handling:** "divided into 5 folds"; "No test data is used in training"; characters/phonemes as targets.
- **Loss:** CTC.
- **Augmentation:** not stated.
- **Training schedule:** "Single training run(~45 epochs of key words + ~6 epochs of unknowns) takes ~60 minutes" on "Nvidia Tesla P100-16GB, Intel Haswell 4vCPUs-26GB".
- **Pseudo-labelling:** none.
- **Inference:** average over 5 fold runs.
- **Reported effect:** char model single run public 88.240% / private 89.357% (validation 98.14% word, 98.47% submission); 5-fold average public 88.706% / private "0.89874"; word model (CTC length 1) single run public 88.760% / private 89.416%.
- **What did not work / limits:** char model "High false negative rate", "More sensitive to incomplete word recordings", "word-character (30-28) ratio is too small for c-models being efficient".

#### Extra, not in the bank list: Rank 6, S4 (comment by bb in discussion/47660, not a writeup)
- "295x295 mel spectrogram from ... kapre" into "Keras InceptionResNetv2 model (with random initial weights) with 3 fully connected layers at the end"; "45 epochs"; "each wav file was dilated in time by a random value between 60% and 100%"; TTA "5 different dilations ... averaged"; single model "0.9005 on the private LB (0.89035 on public)"; "Smaller sizes worked less well." Final "an ensemble of many similarly good models".

### Repos and papers
github.com/xiaozhouwang/tensorflow_speech_recognition_solution (3rd); github.com/heyt0ny/TensorFlow-Speech-Recognition-Challenge-Solution (4th); github.com/ttagu99/speech_recognition (5th, code only); github.com/tugstugi/pytorch-speech-commands (10th); github.com/chengshengchan/model_compression (7th's distillation code); VTLP paper and arXiv 1707.00722 (2nd); mixup arXiv 1710.09412; distillation arXiv 1503.02531; Warden, Speech Commands dataset.

---

## freesound-audio-tagging (Freesound General-Purpose Audio Tagging, DCASE 2018 Task 2)

### Facts
- **Dates:** enabled 2018-03-29; entry and merger deadline 2018-07-24; final "July 31, 2018 AoE (UTC-12)" (API deadline 2018-08-01 11:59 UTC). Research segment; DCASE 2018 Challenge Task 2.
- **Teams:** 556; 638 competitors; 5,671 submissions. Knowledge prize (API). Host also gave a Judges' Award (to Emilia_NTU, topic 67089).
- **Metric (exact):** "Mean Average Precision @ 3 (MAP@3): MAP@3 = (1/U) sum over u of sum over k=1..min(n,3) of P(k), where U is the number of scored audio files in the test data, P(k) is the precision at cutoff k, and n is the number predictions per audio file." Up to 3 labels per file, space-separated. Each clip has one true label.
- **Data (FSDKaggle2018):** "18,873 audio files annotated with labels from Google's AudioSet Ontology", PCM 16-bit 44.1 kHz mono, 41 categories; train "~9.5k samples ... minimum number of audio samples per category in the train set is 94, and the maximum 300", durations 300 ms to 30 s; "~3.7k have manually-verified ground truth annotations and ~5.8k have non-verified annotations"; test "~1.6k samples with manually-verified annotations ... complemented with ~7.8k padding sounds which are not used for scoring" (Data page). Dorfer: the public LB used "300 files (19% of official test data)".
- **Limits:** 2 entries per day, 2 final. External data: "The use of any data coming from Freesound ... other than that provided in the Competition Website is forbidden"; other external data allowed if "published to the Kaggle competition forums within one week" of the deadline. Technical report optional for Kaggle, required for DCASE ranking. Winners had to open-source code (topic 67089).
- **Shake-up:** the private top 3 were public 2, 9 and 15; public #1 (NUDT) finished 4th.

### Final private LB top 10

| Rank | Team | Members | Private MAP@3 | Public rank (score) |
|---|---|---|---|---|
| 1 | Cochlear.ai | Il-Young Jeong, Hyungui Lim | 0.95381 | 2 (0.97508) |
| 2 | Matthias Dorfer CPJKU | Matthias Dorfer | 0.95175 | 9 (0.96511) |
| 3 | Surrey CVSSP | cvssp, Turab Iqbal | 0.95124 | 15 (0.96124) |
| 4 | NUDT | Kele, Cocoxili, DZ Wang, Aadan | 0.94983 | 1 (0.97785) |
| 5 | Emilia_NTU | thomeou, mangeption | 0.94957 | 11 (0.96345) |
| 6 | [ods.ai] Alejandro | Alex | 0.94931 | 17 (0.96068) |
| 7 | Deep Lake | Benjamin Wilhelm, Marcel Lederle | 0.94778 | 7 (0.96622) |
| 8 | SainathAdapa | Sainath Adapa | 0.94328 | 8 (0.96566) |
| 9 | hearingwolistening | Winnerineast, miao007 | 0.94303 | 16 (0.96068) |
| 10 | Daniel Havir | Daniel Havir | 0.94290 | 24 (0.95514) |

Official winners post (topic 67089) lists "Cochlear.ai - 0.953810; Matthias Dorfer CPJKU - 0.951757; Surrey CVSSP - 0.951244" with repos and DCASE reports.

### All published writeups (8 writeups found)

| Rank | Team | URL | Key idea |
|---|---|---|---|
| 1 | Cochlear.ai | DCASE2018 tech report dcase.community/documents/challenge2018/technical_reports/DCASE2018_Jeong_102.pdf; code github.com/finejuly/dcase2018_task2_cochlearai | Single-block DenseNet (logmel and waveform), class-balanced batches, strong mixup + scale aug, multi-head softmax, batch-wise loss masking of noisy outliers, 30-model geometric-mean ensemble |
| 2 | Matthias Dorfer CPJKU | DCASE2018_Dorfer_999.pdf (DCASE 2018 workshop paper); code github.com/CPJKU/dcase_task2; write-up cpjku.github.io/dcase_task2 | VGG-style fully convolutional net, global average pooling over 41 class maps, iterative self-verification of unverified labels; 3-net ensemble |
| 3 | Surrey CVSSP | DCASE2018_Iqbal_89.pdf; code github.com/turab95/dcase2018_task2 | Silence-split chunks, VGG13 / CRNN / gated variants on two log-mel configs, loss weighting + pseudo-label promotion, logistic-regression stacking of 8 models |
| 4 | NUDT | discussion/62634 (writeups/nudt-4th-solution); DCASE2018_Kele_72.pdf; code github.com/Cocoxili/DCASE2018Task2; arXiv 1810.12832 | Inception / ResNet / ResNeXt / DPN on raw, 3-channel log-mel and MFCC + deltas, mixup, meta-learning ensemble |
| 5 | Emilia_NTU | DCASE2018_Nguyen_106.pdf (Judges' Award) | Background-noise normalisation, pseudo-label verification ensemble, label smoothing, 8-model ensemble |
| 7 | Deep Lake | DCASE2018_Wilhelm_109.pdf | 1D CNN on raw audio + 2D CNN on mel combined by a dense net; same-class and different-class mixing augmentation |
| 8 | SainathAdapa | discussion/64262 (writeups/sainathadapa-8th-place-solution); code github.com/sainathadapa/kaggle-freesound-audio-tagging | MobileNetV2 on log-mel + PCA of handcrafted stats, variable-length crops, 300-prediction TTA |
| 21 | Gyat | discussion/62422 (writeups/gyat-best-single-model-0-915-private-lb-score-with) | Small single model (<1.5M params) with only silence removal + chunking: 0.915 private |

Not found: ranks 6, 9, 10 (not on the DCASE results table either). DCASE results page: dcase.community/challenge2018/task-general-purpose-audio-tagging-results.

### Decision log, rank 1: Cochlear.ai (Jeong, Lim)
Source: DCASE2018_Jeong_102.pdf.

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | Preprocessing did not help | "We tried some other techniques including silence removal, pre-emphasis filtering but we could not find meaningful improvements." |
| Hypothesis | Mixup fits audio physics | "an audio signal captured in real-world can be considered as a linear mixture of various 'source' signals. In this perspective, classify x̂ to ŷ could be considered as a task which detects multiple sound events occurring simultaneously." |
| Observation | Strong mixup slows training | "While mixup technique meaningfully prevents overfitting and increases validation/test accuracy, we also found that it makes the minimization of training loss difficult. Therefore, our model and learning strategy is focusing on the training efficiency against strong mixup augmentation." |
| Experiment | Multi-head softmax; single DenseNet block | "we found larger n helps to accelerates the training procedure, while there was no improvement in terms of maximum validation accuracy."; "increasing the number of blocks ... makes the training slower." |
| Experiment | Batch-wise loss masking: drop unverified samples whose loss exceeds 0.8 x the batch max | "mn is 1 if vn = 1 or Cn < µ ... µ = α × max Cn ... α is empirically set to be 0.8" |
| Evidence | "we found that this masking technique improves the cross-validation accuracy about 1 percent point." Public MAP@3: submission 1 "0.975", submission 2 "0.975", single-config submission 3 "0.972". Private (DCASE table): 0.9538 / 0.9506 / 0.9405. |
| Decision | Weighted geometric mean of 3 sample rates x 2 models x 5 folds, weights 0.6 logmel / 0.4 waveform | "Because logmel-based model shows relatively better accuracy in the cross-validation experiments" |

Compute: "about 150s (logmel-based model) and 200s (waveform-based model)" per 1k iterations "using Nvidia Tesla P100 GPU"; 300k iterations per model. Batch 41 (one clip per class), 64,000-sample crops.

### Decision log, rank 2: Matthias Dorfer (with Gerhard Widmer)
Source: DCASE2018_Dorfer_999.pdf.

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | Label noise concentrated in unverified data | "only 3,700 of the 9,500 provided training examples are delivered with manually verified ground truth labels. The remaining non-verified observations are expected to contain a substantial amount of label noise (up to 30-35% in the 'worst' categories)." |
| Hypothesis | A held-out model can vouch for labels | "the neural network would learn the entire training set by heart, even in the presence of noisy labels [23], and its prediction become worthless for the verification strategy." So folds are split so data to verify is never trained on. |
| Experiment | Self-verification rule | Accept an unverified label if it equals the argmax of the mean posterior over K=25 random 384-frame excerpts, "The average of the target class posteriors exceeds 0.95", and "A maximum count of 40 self-verified examples per class is not yet reached." Fine-tune 30 epochs, repeat 10 iterations. |
| Evidence (CV) | "For a single model, this approach improves the classification accuracy from 93.87% to 96.01% on the local validation set." "Already after the first self-verification iteration, we observe a performance improvement to 95.56%." Best at iteration 7. |
| Evidence (LB choice) | "for selecting our final submission we did not rely on the public Kaggle-Leaderboard but on the average performance on our local 4-fold cross-validation setup. Each of our local validation folds contains approximately 900 verified files which is substantially more than the 300 files (19% of official test data) considered for the public leaderboard." |
| Decision | "we trained three similar networks ... (two on spectrogram version-1 and one on spectrogram version-2) and averaged their predictions": private MAP@3 0.9518, public 0.9563. |

Also: "global average pooling over per-class feature maps consistently outperforms networks using fully connected layers"; silence clipping with SoX; train on 384-frame excerpts, test on full 3,000 frames; mixup alpha 0.3; Adam 0.001, batch 100, 500 epochs. Compute: not stated.

### Decision log, rank 3: Surrey CVSSP (Iqbal, Kong, Plumbley, Wang)
Source: DCASE2018_Iqbal_89.pdf.

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | Silence in clips | "some of them contained sections of silence. Long sequences of silence were deemed to be unhelpful, and were therefore detected and removed." Thresholds −48 dBFS, −56 dBFS for transients ("the default was found to overcrop the sounds"). |
| Hypothesis | Pseudo-labelling works only if the relabeller beats the noise | "For pseudo-labeling to be effective, the error rate of the classifier should be lower than the noise rate of the original labels, which was stated to be 35 % at most." |
| Experiment | Loss weights and promotion | "This was set to 0.7 for the original labels and 0.9 with pseudo-labeling." "We used a confidence threshold of 0.7 to promote examples. As this has no effect on its own, it needs to be used in tandem with the second technique." Non-overlapping chunks "gave better results". |
| Evidence (CV, verified train) | Single models 0.950 to 0.958, "Arithmetic Mean 0.968", "Stacking 0.972" |
| Evidence (test, private) | "4-Model Stacking 0.948; 8-Model Stacking 0.951" "the difference is minor. This can be explained by the lack of diversity that the omitted models have to offer." |
| Decision | Logistic regression (L2, class weights) stacker over 8 models |

Compute: not stated.

### Other top-10 writeups
- **Rank 4, NUDT.** "Using ResNeXt, our best single convolutional neural network architecture provides a mAP@3 of 0.967 on the public Kaggle leaderboard, 0.942 on private"; meta-learning ensemble "0.977 on the public ... 0.951 on the private LB". Tested "ImageNet-based pre-trained models, and the models trained from the scratch" (topic 61966). Mixup.
- **Rank 5, Emilia_NTU (Judges' Award).** Background-noise normalisation; pitch shift [−2, −1, 1, 2] semitones, time stretch [0.9 to 1.1], mixup, random erasing, cutout; 3-CNN pseudo-label verification ("3910 first best classifications ... 1060 incorrect" after iteration 1); label smoothing. "our single model and an ensemble of 8 models score 0.941 and 0.963" public. Judges valued the "systematic analysis" though "ensembling was utilized (which was not preferred for the Judges' Award)".
- **Rank 7, Deep Lake.** 1D CNN on raw 44.1 kHz + 2D CNN on mel (hop 256), combined by a dense network; random crop/pad, time shift, same-class and different-class summation augmentation. "The two-second combined model yields the best public leaderboard score". DCASE private 0.9435.
- **Rank 8, SainathAdapa.** librosa trim; log-mel + 350 PCA components of spectral stats ("~97% of the total variance"); MobileNetV2 after two 1x1 convs (5.38M params); random length between 25th and 75th percentile; shift, flip, random erasing, mixup ("anecdotally, each of the data augmentation have helped"); 10 stratified folds, two-stage training (mel-only then mel+PCA: "Attempt to train the model without using this two-stage approach didn't result in as good a model"); TTA "10 (folds) x 6 (lengths) x 5 (tries) gives 300 sets of predictions", geometric mean. Private 0.943289.

### Per-writeup technique blocks (every writeup, from each team's own text)

Context (discussion/67089, official winners post by Frederic Font, 2018-09-28): winners "Cochlear.ai - 0.953810; Matthias Dorfer CPJKU - 0.951757; Surrey CVSSP - 0.951244"; winners had to open-source code. Judges' Award to Emilia_NTU for "an interesting and well-explained approach for dealing with the problem of potentially noisy labels in the non-verified portion of FSDKaggle2018. This self-supervision approach is based on pseudo-labeling and is complemented with label smoothing", noting "model ensembling was utilized (which was not preferred for the Judges' Award)" and valuing "the insights disclosed from the systematic analysis conducted rather than the scores achieved". DCASE 2018 results table (web/dcase18.html) column order verified: "mAP@3 (Private leaderboard)" then "mAP@3 (Public leaderboard)". The public LB is scored on "about 300 samples" (Wilhelm) / "300 files (19% of official test data)" (Dorfer).

#### Rank 1, Cochlear.ai: Il-Young Jeong, Hyungui Lim (DCASE2018 tech report web/d18_Jeong_102.txt; private scores from DCASE results table web/dcase18.html; code github.com/finejuly/dcase2018_task2_cochlearai, not read)
- **Front end:** "No preprocessing step was applied ... except data resampling." Sample rates tried: 16 kHz, 32 kHz and 44.1 kHz ("Low sampling rate may lose useful information in high frequency, but it will be easier to analyze longer temporal range"). Fixed crop "64,000" samples per batch ("equivalent to 4s in case of 16kHz data"); longer clips: segment "from the random offset"; shorter: "zero-padding to the beginning and end of data". Logmel computed on-GPU inside the model with kapre ("logmel transform as a low-level module in our model by using kapre"); input waveform first normalised by BatchNorm, then logmel, then "BN for each frequency", reshaped to (time, frequency, 1). n_fft, hop, n_mels, fmin/fmax: not stated. Waveform model: logmel and BN+Reshape removed, BN'd waveform concatenated to Conv outputs, 3x3 Conv replaced by 1x3.
- **Model / backbone:** single-block DenseNet ("our model consist of a single block architecture so the very first logmel or waveform can be reached even to the very last layer"). DenseNet-k module: BN+ReLU+1x1 Conv(k), BN+ReLU+3x3 Conv(k), Squeeze-and-Excitation, Concat, 2x2 max pool after each module (waveform: 1x3 conv, 1x2 pool). Logmel-based: "Low-level-15, 8 DenseNet modules of k=(16, 32, 64, 128, 256, 512, 512, 512), 8-head Classifier. About 11M trainable parameters". Waveform-based: "Low-level-1, 15 DenseNet modules of k=(2, 4, 8, 16, 32, 64, 128, 256, 512, ..., 512), 8-head Classifier. About 16M trainable parameters." Trained from scratch (no pretrained weights mentioned).
- **Head / pooling:** n-head classifier: Dense (n multi-head) then "GAP + Softmax" per head, outputs averaged ("output is obtained by averaging multiple softmax outputs"); n = 8.
- **Label handling:** class-balanced batches: "one batch has one data for each class, thus the batch size was 41." Batch-wise loss masking for noisy (unverified) labels: m_n = 1 "if v_n = 1 or C_n < µ", else 0, with "µ = α × max C_n" over the mini-batch, "α is empirically set to be 0.8"; verified samples never masked; "eliminates the several data with largest error to gradient calculation". Folds: 5-fold CV.
- **Loss:** cross-entropy with the per-sample mask above (J-hat = sum of m_n C_n).
- **Augmentation:** mixup with λ ~ "Beta(0.4, 0.4)", constrained "λ > 0.5, so the data of target class ... is always predominant"; partner class "randomly selected". Scale augmentation combined with mixup: x-hat = wλ x_j / max|x_j| + w(1 minus λ) x_k / max|x_k|, "w is random variable with uniform distribution" (range not stated).
- **Training schedule:** Keras, Adam; "lr to be 1e-3 for first 150k mini-batch iteration, 1e-4 for next 100k and 1e-5 for the last 50k" (300k iterations). Validation "evaluated for every 1k iteration and the best model was saved". "about 150s (logmel-based model) and 200s (waveform-based model)" per 1k iterations "using Nvidia Tesla P100 GPU". Batch 41.
- **Pseudo-labelling / distillation / semi-supervised:** none stated.
- **Inference:** Submission 1: weighted geometric mean y = exp((1/N) sum w_n log y_n), "w_n to be 0.6 for the outputs from logmel-based models and 0.4 for waveform-based models", over "3 (sampling rate) × 2 (model) × 5 (CV)" = 30 models. Submission 2: 16 and 32 kHz only, 2 x 2 x 5 = 20 models. Submission 3 (Judges' Award candidate): "Only 32kHz sampling rate and logmel-based model", 5 CV models. TTA and test window handling: not stated. Runtime: not stated.
- **Reported effect of each technique (CV/LB):**
  - Batch-wise loss masking: "improves the cross-validation accuracy about 1 percent point" (CV).
  - Multi-head softmax: "larger n helps to accelerates the training procedure, while there was no improvement in terms of maximum validation accuracy" (CV, no number).
  - Single dense block: "increasing the number of blocks ... makes the training slower" (no number).
  - Mixup: "meaningfully prevents overfitting and increases validation/test accuracy" but "makes the minimization of training loss difficult" (no number).
  - Logmel vs waveform: "logmel-based model shows relatively better accuracy in the cross-validation experiments" (no number).
  - Submission 1 (30 models): public "0.975" (report); DCASE table private 0.9538 / public 0.9751.
  - Submission 2 (20 models): public "0.975"; DCASE table private 0.9506 / public 0.9751.
  - Submission 3 (5 models, 32 kHz logmel): public "0.972"; DCASE table private 0.9405 / public 0.9729.
  - Kaggle final private (67089): 0.953810.
- **What did not work:** "We tried some other techniques including silence removal, pre-emphasis filtering but we could not find meaningful improvements." (no numbers)

#### Rank 2, Matthias Dorfer CPJKU (with Gerhard Widmer) (DCASE 2018 workshop paper web/d18_Dorfer_999.txt; code github.com/CPJKU/dcase_task2 and write-up cpjku.github.io/dcase_task2, not read)
- **Front end:** normalise audio "to a dB-level of −0.1"; clip leading/trailing silence with SoX (example Knock clip "from 435 to only 186 frames"). Resample to "32,000 Hz", STFT with "1024-sample hann windows". Version-1: hop "192 samples", "perceptual weighting to the individual frequency bands of the power spectrogram" (librosa.core.perceptual_weighting), "mel-scaled filterbank yielding 128 frequency bins". Version-2: hop "128 samples", no perceptual weighting, "takes the logarithm of the power spectrogram", "logarithmic filter-bank again resulting in 128 frequency bins". Fixed length "3000 frames": "simply repeat a given excerpt in case it is too short and clip it at 3000 frames in case it is too long". fmin/fmax not stated. Training input 1 x 384 x 128.
- **Model / backbone:** VGG-style fully convolutional net (Table 1): 5x5 Conv stride 2 64, 3x3 Conv 64, pool + Dropout(0.3); 2x 3x3 Conv 128, pool + Dropout(0.3); 3x3 Conv 256 (+Dropout 0.3) x2; 3x3 Conv 384 (+Dropout 0.3) x2, pool; 2x 3x3 Conv 512, 1x2 pool + Dropout(0.3); 2x 3x3 Conv 512, 1x2 pool + Dropout(0.3); 3x3 Conv (pad 0) 512 + Dropout(0.5); 1x1 Conv 512 + Dropout(0.5); 1x1 Conv 41 + BN. All BN + ReLU. "this model comprises 14,865,124 trainable parameters." Three "slightly modified versions" used for submission. Pretrained: not stated (none mentioned).
- **Head / pooling:** "global average pooling layer over 41 feature maps (one for each class) followed by a softmax activation".
- **Label handling:** Stratified 4-fold CV built separately on verified and unverified subsets ("eight stratified splits, each preserving the original label distribution ... assemble the eight sub-splits into four distinct folds"); model selection only on verified validation data ("the unverified data is not considered for model selection"). Iterative self-verification: for each held-out unverified clip, average posteriors of "K = 25" random 384-frame excerpts; accept the label if (1) it matches argmax of the mean posterior, (2) "The average of the target class posteriors exceeds 0.95", (3) "A maximum count of 40 self-verified examples per class is not yet reached" (to avoid "shifting the original label distribution"). Fine-tune on official verified + self-verified; repeat "in a loop for ten times"; no reset of weights between iterations; select iteration with "lowest average validation loss on the officially verified validation data".
- **Loss:** not stated explicitly (41-way softmax; cross-entropy implied, UNVERIFIED).
- **Augmentation:** random 384-frame excerpts at train time; "mixup-data augmentation with an alpha of 0.3" (initial training only; "We do not use mixup data augmentation in this stage anymore" for fine-tuning).
- **Training schedule:** Adam, "initial learning rate of 0.001", "mini-batch size of 100", "500 epochs, where we linearly decay the learning rate to zero starting from epoch 100". Fine-tuning: "30 epochs with an initial learning rate of 0.0002, which is again decayed to zero starting after five epochs". Best iteration 7 ("fine-tuned for 7 × 30 epochs"). Hardware/time: not stated.
- **Pseudo-labelling / distillation / semi-supervised:** the self-verification loop above ("a version of 'supervised' pseudo labeling").
- **Inference:** full 3000-frame spectrogram at test ("technically possible as our network is fully convolutional"). Ensemble: "three similar networks ... (two on spectrogram version-1 and one on spectrogram version-2) and averaged their predictions". Submission selected by local 4-fold CV, not the public LB ("Each of our local validation folds contains approximately 900 verified files which is substantially more than the 300 files (19% of official test data) considered for the public leaderboard").
- **Reported effect of each technique (CV/LB):**
  - Initial model (all data incl. unverified): best mean validation accuracy "93.87%" (CV, 4 folds; figure shows 93.86672).
  - Self-verification after iteration 1: "95.56%" (CV).
  - Self-verification best, iteration 7: "96.01%" (CV); summary: "improves the classification accuracy from 93.87% to 96.01% on the local validation set".
  - Final 3-net ensemble (Table 2): Public MAP@3 0.9563 (accuracy 93.688), Private 0.9518 (accuracy 92.610), Public & Private 0.9526 (accuracy 92.812). Kaggle official private (67089): 0.951757.
  - GAP over class maps: "consistently outperforms networks using fully connected layers as a classification output" (no number).
  - Per-class: F-score "above 0.8 for all classes except for Squeak, Fireworks, and Glockenspiel".
- **What did not work:** fully connected classification heads (vs GAP), no number. Nothing else stated.

#### Rank 3, Surrey CVSSP: Turab Iqbal, Qiuqiang Kong, Mark D. Plumbley, Wenwu Wang (DCASE2018 tech report web/d18_Iqbal_89.txt; code github.com/turab95/dcase2018_task2, not read)
- **Front end:** silence detection by framewise RMS threshold; non-silent sections "extracted and considered as separate inputs"; silence between sections "at least 500 ms"; "500 ms of 'silence' was retained at the beginning and end of each section". Thresholds: "default value of −48 dBFS and a less-aggressive value of −56 dBFS" for transient sounds ("the default was found to overcrop the sounds"). Downsample 44.1 kHz to 32 kHz; log-mel. Config A: 32 000 Hz, window 1024, hop 512, 64 mel bands. Config B: 32 000 Hz, window 512, hop 256, 64 mel bands. Chunks "128 × 64" (time x mel) = "2 s chunks and 1 s chunks for configurations A and B"; "non-overlapping, as this gave better results"; short inputs padded; remainder gets an extra end-aligned chunk. Normalisation: not stated.
- **Model / backbone:** four architectures x two log-mel configs = 8 models. VGG13 ("essentially equivalent to the VGG13 network"): 5 blocks of 2x [3x3 conv, BN, ReLU] with widths 64, 128, 256, 512, 512 and 2x2 max pool. CRNN: VGG13-style conv then frequency-only averaging, "Bi-GRU, 512", then time averaging. GCNN and GCRNN: each conv replaced by a gated conv (GLU). Params and pretraining: not stated (from scratch implied).
- **Head / pooling:** global average pooling, softmax (41 classes); CRNN averages over frequency, then Bi-GRU, then averages time steps.
- **Label handling:** 5 CV folds "ensuring that there was a similar number of verified examples in each fold". Unverified loss weight "0.7 for the original labels and 0.9 with pseudo-labeling". Pseudo-labelling: "relabel the unverified examples automatically using a previously-trained classifier" (same system trained with original labels); rationale: "the error rate of the classifier should be lower than the noise rate of the original labels, which was stated to be 35 % at most". Promotion: unverified to verified "if a previously-trained classifier agreed with the labels with high confidence", threshold "0.7"; "As this has no effect on its own, it needs to be used in tandem with the second technique" (loss weighting).
- **Loss:** cross-entropy with per-sample weights (sample weights mixed along with mixup).
- **Augmentation:** mixup with λ ~ "B(1.0, 1.0)", "a different value was used for each mixing pair"; sample weights mixed the same way.
- **Training schedule:** Adam; batch size 128; learning rate 0.0005; LR decay factor 0.9 every 2 epochs ("Decay rate is the number of epochs until the learning rate is decayed"). Number of epochs, hardware, time: not stated.
- **Pseudo-labelling / distillation / semi-supervised:** pseudo-labelling + promotion as above.
- **Inference:** chunk predictions merged to clip level with geometric mean ("less sensitive to outliers than the arithmetic mean"); "top four epochs were selected based on performance on the validation set" (MAP) and merged with arithmetic mean. Ensemble: stacking, logistic regression with L2 penalty on concatenated OOF probabilities (N x 8K, K=41), "class weights to compensate for class imbalance and sample weights".
- **Reported effect of each technique (CV/LB):** (Table 4, OOF on manually-verified training examples, config A only)
  - VGG13 0.950, GCNN 0.951, CRNN 0.952, GCRNN 0.958 (CV MAP@3).
  - Arithmetic Mean 0.968 (CV): "performs much better than all of the single models, by almost 2 %".
  - Stacking 0.972 (CV): "The weight-learning capability of stacking, with respect to model and class, appears to help."
  - Test, private subset (Table 5): "4-Model Stacking 0.948" (VGG13 and CRNN omitted), "8-Model Stacking 0.951"; "the difference is minor. This can be explained by the lack of diversity that the omitted models have to offer." Baseline 0.694. Kaggle official private (67089): 0.951244.
  - Bi-GRU temporal modelling: "our experiments suggested that it helped" (no number). Gated conv: "it has worked well for this task too" (no number). Non-overlapping chunks: "gave better results" (no number).
- **What did not work:** promotion alone ("has no effect on its own"); overlapping chunks (worse, no number); default −48 dBFS threshold over-cropped transients.

#### Rank 4, NUDT: Kele Xu, Boqing Zhu, Dezhi Wang et al. (discussion/62634 writeup, discussion/61966, DCASE2018 tech report web/d18_Kele_72.txt, arXiv 1810.12832 fetched to web/arxiv_1810.12832.txt; code github.com/Cocoxili/DCASE2018Task2, not read)
- **Front end:** random 1.5 s snippet each epoch ("The selected section is different in each epoch"). Raw wave: "1.5×44100 = 66150 samples". Log-mel and MFCC: "64-dimensional", "frame width of 80ms and a frame shift of 10ms", delta and delta-delta "with a window size of 9", stacked to "3 × 64 × 150". fmin/fmax and normalisation: not stated.
- **Model / backbone:** Xception, ResNet-50 ("depth of 50 layers"), ResNeXt ("cardinality and the width of bottleneck are chosen as 32 and 4"), Wave-ResNeXt (1D conv "to simulate a band-pass filter", "multi-scale convolution" front end then ResNeXt), SE-ResNeXt, DPN. arXiv also lists VGG, Inception, DenseNet (7 architectures compared). Two init modes: "ImageNet-based pre-trained model to initialize the weights, and the training the weight from scratch". Level-1 members in the final stack (tech report): "ResNeXt using the log mel with mixup, ResNeXt using the raw wave without mixup; ResNet using the log mel without mixup, ResNet using the wave with mixup, DPN using the log mel with mixup".
- **Head / pooling:** not stated for the CNNs. Level 2: gradient boosted trees over concatenated 41-class OOF probabilities + handcrafted statistics.
- **Label handling:** "random split the data into 5 folds". Sample re-weight in the level-2 learner (arXiv only): verified weight 1.0, non-verified weight "a constant value r (smaller than 1)", grid-searched; best r = 0.6. Not mentioned in the tech report.
- **Loss:** not stated for CNNs; level 2 objective = sum of convex loss with r-weighted non-verified terms + L1/L2 regulariser (arXiv).
- **Augmentation:** mixup "α ∈ Beta(3, 3)" (tech report; applied on raw wave or time-frequency input). arXiv instead says "mixup-data augmentation with an ratio of 0.2" (discrepancy between sources, UNVERIFIED which was used in the final system).
- **Training schedule:** CNN optimizer, LR, epochs, batch, hardware: not stated. Level 2: tech report "XGBoost ... default hyper parameters ... maximum depth is set to 3"; arXiv "LightGBM ... max depth ... 3 and learning rate was set at 0.03", feature and sample subsample 0.7 (discrepancy between sources).
- **Pseudo-labelling / distillation / semi-supervised:** none stated.
- **Inference:** two-level stacking (meta-learning ensemble). Handcrafted meta-features: tech report "max value, min value, variance value, skewness for the MFCC"; arXiv "mean, variance, variance of the derivative, skewness and kurtosis" on raw signal and MFCC. Test-time crop handling: not stated. In discussion/61966 Kele says "we ensemble 3 models to get: 0.973", "7 models to get our current score: 0.976" (public, mid-competition).
- **Reported effect of each technique (CV/LB):**
  - Best single CNN, ResNeXt: public "0.967", private "0.942" (62634).
  - Meta-learning ensemble: public "0.977" ("rank 1 of 555"), private "0.951" (62634); baseline public 0.70. Kaggle bank private 0.94983.
  - Mid-competition (61966): single ~0.967, 3-model 0.973, 7-model 0.976 (public).
  - Pretraining: "sometimes, the model trained from the scratch provides better performance than the pre-trained" (61966 comment); arXiv Fig. 3: "With the network pre-trained with the computer vision data, the CNN models can provide better performance with comparison to the model trained from scratch" and "log mel feature achieves better mAP@3 than MFCC using all CNN architectures" (bar values not extractable from text).
  - Statistical features + sample re-weight (arXiv Table 1, evaluated on "the 1600 manually-verified samples"): with TF for r = 0.0/0.2/0.4/0.6/0.8/1.0: 0.944 / 0.946 / 0.953 / 0.958 / 0.947 / 0.946; without TF: 0.935 / 0.935 / 0.946 / 0.947 / 0.943 / 0.939 (column mapping reconstructed from pdftotext order, UNVERIFIED; consistent with "boosted with r as 0.6" and abstract 0.958).
  - XGBoost over linear regression, SVM, Random Forest: "provided better classification performances in our experiment" (no number).
- **What did not work:** not stated beyond the scratch vs pretrained ambiguity.

#### Rank 5, Emilia_NTU: Thi Ngoc Tho Nguyen, Ngoc Khanh Nguyen, Douglas L. Jones, Woon Seng Gan (DCASE2018 tech report web/d18_Nguyen_106.txt, Judges' Award; DCASE table web/dcase18.html; comment by thomeou in discussion/62422)
- **Front end:** librosa silence trim, then "remove frames whose energies fall below the 10th percentile of all the frame energies"; short clips repeated "instead of zero padding". STFT: "sampling rate of 44.1 kHz, length-1024 FFTs, hanning window with 50% overlap". Log-mel via librosa, "maximum frequency of 18000 kHz" (sic) and "mel frequency filter bank of size 96". Background noise normalisation: per clip, per-frequency noise floor x_noise(i) = a percentile ("let say 10th") of magnitude in band i; X_bgnorm = X / x_noise. Patches normalised "with the mean and standard deviation of all frames of all audio samples in the training set". Patch sizes (128, 96), (171, 96), (257, 96) = 1.5 s, 2 s, 3 s.
- **Model / backbone:** VGG-variant CNN, 11 layers "similar to Vggish": Conv1 2x [3x3, 24], Conv2 2x [3x3, 48], Conv3 2x [3x3, 48], Conv4 2x [3x3, 64] (BN, ReLU, maxpool stride 2 per stage), Conv5 1x1 64, dropout, 128 fc, dropout, 41 fc softmax; "5.48 x 10^5" parameters for 128x96 input. Multi-input variant: "local mean and local standard deviation across all mel-frequency bands of each input patch" through FC 64 and 10, concatenated to the first FC. thomeou's comment: best single model "around 700K" parameters. No pretraining stated.
- **Head / pooling:** flatten into FC 128 then 41-way softmax (Table 1); no global pooling stated.
- **Label handling:** 80/20 train/dev split; MAP@3 for model selection. Iterative pseudo-label verification with a 3-CNN ensemble (1.5 s, 2 s with background-noise-normalised STFT, 3 s), geometric mean ("higher score on PLB than arithmetic mean"); start from verified labels; add unverified samples whose pseudo-label matches the given label with probability > 0.5. Iteration 4: add "569 out of 576 first best classification with probabilities above 0.1"; "relabel 152 samples out of 827 incorrect classification which has probability greater than 0.5". Final: "8039 verified samples and 1424 non-verified samples". Remaining 1424 trained with label smoothing.
- **Loss:** cross-entropy with label smoothing: target 1 minus (k minus 1)/k x ε, non-target ε/k, "We sample ε from a uniform distribution between 0.1 and 0.3."
- **Augmentation:** offline librosa pitch shift "[−2, −1, 1, 2]" semitones and time stretch "[0.9, 0.95,1.05, 1.1]"; on-the-fly mixup, random erasing, cutout (parameters not stated). "The data augmentation improves the performance of the algorithm".
- **Training schedule:** optimizer, LR, epochs, batch, hardware, time: not stated.
- **Pseudo-labelling / distillation / semi-supervised:** Table 2 progress (iteration: verified / newly added / correct@1 / @2 / @3 / incorrect / remaining non-verified / MAP3 vs given labels): Iter 0: 3710 verified, 5763 non-verified. Iter 1: 3710 / 2680 / 3910 / 537 / 256 / 1060 / 5763 / 0.740. Iter 2: 6390 / 687 / 1420 / 473 / 276 / 914 / 3083 / 0.567. Iter 3: 7077 / 393 / 900 / 456 / 195 / 845 / 2396 / 0.498. Iter 4: 7470 / 569 / 576 / 379 / 221 / 827 / 2003 / 0.419. Stopped "at iteration 4 when the number of incorrect classifications reach plateau".
- **Inference:** sliding-window patches "with hop size of 8 frames", average patch probabilities. Final: ensemble of Models 1 to 8 (combination rule for the 8-model submission: not stated; geometric mean stated for the 3-model pseudo-label ensemble).
- **Reported effect of each technique (CV/LB):** (all public LB unless noted)
  - Model 1 (all data, 1.5 s, no silence removal/bg norm/aug/smoothing/pseudo-label): 0.912.
  - + Model 2 (2 s, background noise normalisation): ensemble 0.928; Model 2 alone "slightly lower" than Model 1 on dev set.
  - + Model 3 (1.5 s, silence removal, data augmentation): ensemble 0.950 ("This big jump on PLB shows the importance of data augmentation and silent removal").
  - Pseudo-label 3-model ensembles at iterations 1, 2, 3: 0.899, 0.932, 0.937.
  - + Models 4 to 6 (iteration 4): 6-model ensemble 0.956.
  - Model 7 (relabelled data + label smoothing, 1.5 s): 0.941, "higher than any other single model"; 7-model ensemble 0.961.
  - + Model 8 (relabelled, label smoothing, 2 s, bg norm, multiple inputs): 8-model ensemble 0.963.
  - DCASE table (private / public): NTU_ensemble8 0.9496 / 0.9635; NTU_labelsmoothing 0.9251 / 0.9413; NTU_bgnormalization 0.9213 / 0.9297; NTU_en8_augment_test 0.9478 / 0.9601. Kaggle bank private 0.94957.
  - thomeou comment in 62422 gives best single model "Private LB: 0.9413 Public LB: 0.9251" with "pitch shift, time stretch, mix-up, erase" and "label smoothing"; this is the reverse of the DCASE table and the report (Model 7 = 0.941 public), so the comment likely swapped the two (UNVERIFIED).
- **What did not work:** none stated as failing; notes that the iteration-3 pseudo-label ensemble (7077 samples) scored below the Model 1+2+3 ensemble trained on all data: "the network can tolerate noisy labels and do better with more data".

#### Rank 7, Deep Lake: Marcel Lederle, Benjamin Wilhelm (DCASE2018 tech report web/d18_Wilhelm_109.txt; DCASE table web/dcase18.html)
- **Front end:** CNN AUDIO: "normalized array of audio samples with a sampling rate of 44.1 kHz" (normalisation method not stated); input (44100,1), (88200,1), (132300,1) for 1, 2, 3 s. CNN SPEC: mel spectrogram via librosa "with a hop-length of 256"; inputs (128, 170, 1), (128, 300, 1), (128, 400, 1) (128 mel bands implied by shape); n_fft, log scaling, fmin/fmax not stated. Spectrogram precomputed; augmentation on the fly.
- **Model / backbone:** CNN AUDIO: 1D VGG/AlexNet-like: conv1d 11x32 x2, maxpool 8 or 16, conv1d 9x64 x2, maxpool 16, conv1d 7x128 x2, maxpool 16, conv1d 11x32 x2 (output 256 channels per figure), maxpool 16, dense 512, softmax 41; ReLU after conv/dense, BN after pool/dense. CNN SPEC: conv2d 4x4x64 x3 with pools, conv2d 3x3x128 x2 with 2x4 and 2x2 pools, conv2d 3x3x256 x2 with pools, dense 256, softmax 41. CNN COMB: drop the dense layers of both, concatenate features, "five dense layers including the output layer with 41 classes. The hidden dense layers have 512, 256, 256 and 128 neurons". Single 2 s combined model "total number of 3,136,649 parameters". From scratch.
- **Head / pooling:** flatten/concatenate into dense stack (no global pooling stated).
- **Label handling:** 5 stratified folds ("each training example is used once for validation and four times for training"). No noisy-label handling stated.
- **Loss:** not stated (different-class augmentation requires predicting mixture weights, so soft targets).
- **Augmentation:** random crop for long clips; random zero-padding position for short clips, and "If an audio sample fits multiple times (e.g. n times) into the model input it appears k ∈ {1, . . . , n} times with a probability of 1/n"; uniformly random time shift; same-class augmentation ("multiple audio samples with the same class are summed up with random weights"); different-class augmentation (summed with random weights, "The model is then required to predict the weights of each class included"). Applied to both raw audio and mel spectrogram.
- **Training schedule:** Keras; train CNN AUDIO and CNN SPEC from scratch, then freeze their feature parts and train only the COMB dense layers. Optimizer, LR, epochs, batch: not stated.
- **Pseudo-labelling / distillation / semi-supervised:** none.
- **Inference:** sliding crops with "step size is 5120 frames which is about 0.12 seconds", combined by geometric mean; short clips padded at multiple positions, same step; final = top 3 by geometric mean over the 5 fold models. Judges' Award variant: one 2 s combined model, step "51200 frames which are about 1.2 seconds": "inference on all 9397 test audio clips with a total length of almost 15 hours took only about 11 minutes on a Dell notebook with a Nvidia GTX 1050 GPU", "one minute worth of audio clips only takes about 0.74 seconds", public "0.956".
- **Reported effect of each technique (CV/LB):** Table 1, validation mAP@3 (min / max / avg over folds) and public LB:
  - CNN AUDIO 1 s: 0.879 / 0.901 / 0.887, public 0.920; 2 s: 0.876 / 0.905 / 0.890, public 0.921; 3 s: 0.895 / 0.894 / 0.884 (as printed), public 0.935.
  - CNN SPEC 1 s: 0.928 / 0.947 / 0.933, public 0.930; 2 s: 0.932 / 0.944 / 0.932, public 0.950; 3 s: 0.928 / 0.945 / 0.936, public 0.935.
  - CNN COMB 1 s: 0.943 / 0.963 / 0.953, public 0.955; 2 s: 0.949 / 0.958 / 0.954, public 0.966; 3 s: 0.945 / 0.966 / 0.954, public 0.956.
  - "The two-second combined model yields the best public leaderboard score". Combined vs single: "performs significantly better than both single models".
  - DCASE table (private / public): Wilhelm_UKON_task2_1 0.9435 / 0.9662; Wilhelm_UKON_task2_2 (single fast model) 0.9416 / 0.9568. Kaggle bank private 0.94778.
- **What did not work:** not stated.

#### Rank 8, SainathAdapa (discussion/64262 writeup; repo file approaches_all.md fetched to gh/sainath_approaches_all.md; code github.com/sainathadapa/kaggle-freesound-audio-tagging)
- **Front end:** "librosa.effects.trim" for leading/trailing silence; precomputed log mel-spectrogram. Parameters from approaches_all.md final rows: "sr=22050, n_fft=1764, hop_length=220, n_mels=64"; model input shape (64, None, 1). Additional features: summary statistics of spectral and time-based features (approaches_all NB 9: "summary metrics for MFCC, Chromagra, Spectral centroid, Tonal Centroid features, etc."), PCA, "Top 350 features ... ~97% of the total variance".
- **Model / backbone:** BN, Conv2D(10, 1x1, relu), Conv2D(3, 1x1, relu) to make 3 channels, then MobileNetV2(include_top=False) (2,257,984 params in summary). Code calls MobileNetV2 without a weights argument; Keras default would be ImageNet weights, but the writeup does not say whether pretrained weights were used (UNVERIFIED). "Total params: 5,378,330".
- **Head / pooling:** GlobalAveragePooling2D (1280) concatenated with BN'd 350 PCA features, Dense 1536 relu + BN, Dense 384 relu + BN, Dense 41 softmax. GAP "allows the model to accept inputs of various lengths".
- **Label handling:** "Ten folds (stratified split as there is class imbalance)". F5 variant "Trained with balanced class weights". No noisy-label handling stated.
- **Loss:** not stated (softmax, categorical cross-entropy implied, UNVERIFIED).
- **Augmentation:** per batch a random length between the 25th and 75th percentile of train file lengths; shorter padded, random span from longer. "horizontal/vertical shift, horizontal flip", random erasing (cutout), mixup ("proportion chosen from Beta distribution"; approaches_all: "MixUp(1,1)", ImageDataGenerator "width_shift_range=0.6, horizontal_flip=True"). "anecdotally, each of the data augmentation have helped in improving the loss."
- **Training schedule:** two-stage per fold: train a mel-only model, load weights into the mel+PCA model and continue. "Attempt to train the model without using this two-stage approach didn't result in as good a model". approaches_all mentions CyclicLR (NB 39-02 "Trained using ReduceLROnPlateau instead of CyclicLR") and an Adam(lr=0.0001) compile in one architecture; final-run optimizer/epochs/batch: not stated in the writeup.
- **Pseudo-labelling / distillation / semi-supervised:** none.
- **Inference:** "Six different lengths selected at equal intervals between the 25th and 75th percentile"; 5 random spans per length; "10 (folds) x 6 (lengths) x 5 (tries) gives 300 sets of predictions", combined "using geometric mean", top 3.
- **Reported effect of each technique (CV/LB):** final private "0.943289" (writeup). approaches_all.md public / private:
  - F1, MobileNetV2, first 512 frames, 10 folds: 0.954595 / 0.937644.
  - F2, F1 + randomised length per batch and random spans: 0.963455 / 0.944187.
  - F3, F1 + PCA features: 0.962347 / 0.939697.
  - F4, F2 + PCA: 0.966223 / 0.939183.
  - F5, F4 + balanced class weights: 0.964562 / 0.943674.
  - Exploration (single fold unless stated): MFCC 2 s CNN 0.799557 / 0.745958 (2 of 10 folds); LightGBM on tabular stats 0.869324 / 0.857197 (10 folds); dense NN on PCA-350 0.827242 / 0.803438; custom CNN 501 frames 0.881506 / 0.849729; + PCA features 0.9086387 / 0.877469; + balanced class weights 0.920819 / 0.879266; MobileNet 0.918604 / 0.920323; MobileNetV2 0.937984 / 0.915447; randomised frame length per epoch 0.939091 / 0.926353.
  - Which F row (or blend) produced 0.943289 is not stated (UNVERIFIED).
- **What did not work:** single-stage training of mel+PCA model ("didn't result in as good a model", no number); approaches_all: pretrained SoundNet features + Random Forest val acc 0.55; MelSpec instead of MFCC in early small CNN 0.739202 / 0.715678 vs 0.799557 / 0.745958 (different fold counts); Flatten instead of GAP (NB 19 val loss 0.9914 vs NB 18 1.2478, not an LB comparison).

#### Rank 21, Gyat (discussion/62422 writeup)
- **Front end:** "only silence removal and chunking was used. (No label refinement, no mixup)." Feature engineering credited but not described ("its strength comes from the feature engineering, which followed a little-bit different approach than what has been discussed here in the forums"); in 62634 Gyat says "My feature engineering process seems similar to yours" (NUDT: log-mel/MFCC + deltas; UNVERIFIED as a description of Gyat's features).
- **Model / backbone:** "CNN", "Number of Parameters: Less than 1.5M". Architecture details not stated.
- **Head / pooling:** not stated.
- **Label handling:** no label refinement; 5 folds.
- **Loss:** not stated.
- **Augmentation:** none in the best model; mixup variant tested.
- **Training schedule:** "Number of folds: 5"; rest not stated. Joined "around 3 weeks back".
- **Pseudo-labelling / distillation / semi-supervised:** none. In 62634 comment Gyat mentions a meta-learning (stacking) scheme similar to NUDT's (details not stated).
- **Inference:** not stated.
- **Reported effect of each technique (CV/LB):**
  - Best single model: private 0.915, public 0.921.
  - Same process with mixup: private 0.907, public 0.925 (mixup helped public, hurt private).
  - In 61966 Gyat says "The maximum performance I could squeeze out is only ~0.94 on single model, weights trained from scratch and without noisy label correction" (mid-competition, presumably public LB, UNVERIFIED).
  - Other single models posted in the thread: thomeou (Emilia_NTU, rank 5) see rank 5 block; Artyom Palvelev (rank 81) "double GRU on MFCC. 200k parameters. Private LB score 0.869, public LB 0.906".
- **What did not work:** mixup on private LB (0.907 vs 0.915). "I wish I had submitted these results in the technical report and final submission". Shake-up noted: "given how the Public and Private LB split has been performed".

### Repos and papers
Fonseca et al., "General-purpose Tagging of Freesound Audio with AudioSet Labels: Task Description, Dataset, and Baseline", arXiv 1807.09902. Repos listed in the table. Xu et al. arXiv 1810.12832 (4th).

---

## freesound-audio-tagging-2019 (Freesound Audio Tagging 2019, DCASE 2019 Task 2)

### Facts
- **Dates:** enabled 2019-04-04; entry and merger deadline 2019-06-03 23:59 UTC; "June 11, 2019 11:59 AM UTC - Final submission deadline" (Timeline); API deadline 2019-06-17 (stage-2 window). Research segment.
- **Teams:** 880 (API); 520 competitors; the final private LB has 418 rows (teams whose kernels ran on stage 2; topic 96688 tracks teams dropping out and returning around 408 to 415).
- **Prize:** $5,000: "1st Place - $2,200; 2nd Place - $1,200; 3rd Place - $800; Judges' Award - $800".
- **Metric (exact):** "label-weighted label-ranking average precision (lwlrap ...). This measures the average precision of retrieving a ranked list of relevant labels for each test clip ... The novel 'label-weighted' part means that the overall score is the average over all the labels in the test set, where each label receives equal weight". Submission: a probability for each of 80 labels per clip, file named `submission.csv`.
- **Data (FSDKaggle2019):** 80 AudioSet labels; curated subset (Freesound, manual labels) "Total number of clips: 4970; Total duration: 10.5 hours", "75 [clips/class] except in a few cases"; noisy subset (YFCC Flickr soundtracks) "Number of clips/class: 300; Total number of clips: 19815; Avge number of labels/clip: 1.2; Total duration: ~80 hours", mostly 15 s; test manually labelled from FSD, so train/test domain mismatch is expected; "The second-stage test set is approximately three times the" size of stage 1 (Data page).
- **Compute limits (Kernels Requirements, exact):** "CPU Kernel <= 4 hours run-time; GPU Kernel <= 1 hours run-time; No internet access enabled; External data and pre-trained models are **not** allowed. If you train your model offline, you *may* upload your model as a Kaggle dataset ...; No custom packages enabled in kernels". Kernels-only, two-stage: kernels re-run on a private test set.
- **Limits:** 2 per day, 2 final; max team size 5 (API). Rules: "You may not use data other than the Competition Data".
- **Judges' Award criteria:** DCASE submission required, "Usage of both curated train set and noisy train set is mandatory", single models "strongly preferred", report parameter count.
- **Stage-2 re-run bug:** topic 98017 (Addison Howard, 2019-06-30): "a bug related to dataset versioning. Specifically, if a dataset version on a kernel was changed between it's submission and our re-run, it may have resulted in a lower than expected score, or potentially an error ... We expect this to result in leaderboard changes, including potentially in-the-money and medal positions". Vopani's index (topic 97834): 1st place "-- 2nd place before LB fix"; 2nd place "-- 1st place before LB fix". OsciiArt: "private 0.75787 (4th before pending)". The API public scores for every team read 0.00000 (public rank column below is therefore meaningless; listed for completeness).

### Final private LB top 10

| Rank | Team | Members | Private lwlrap | Public rank (API) |
|---|---|---|---|---|
| 1 | Ruslan Baikulov | Ruslan Baikulov | 0.75980 | 358 (0.00000) |
| 2 | the art of ensemble | SeuTao, qrfaction, Gary, viper mdl | 0.75913 | 306 (0.00000) |
| 3 | Dmytro Danevskyi | Dmytro Danevskyi | 0.75892 | 287 (0.00000) |
| 4 | [kaggler-ja/AIMS] OUmed | OsciiArt, Jsato | 0.75787 | 408 (0.00000) |
| 5 | Janek Ebbers | Janek Ebbers | 0.75521 | 376 (0.00000) |
| 6 | Miguel Pinto | Miguel Pinto | 0.75421 | 290 (0.00000) |
| 7 | [kaggler-ja] Shirogane | Hidehisa Arai, uratatsu, kaerururu | 0.75302 | 315 (0.00000) |
| 8 | Eric Bouteillon | Eric Bouteillon | 0.75190 | 253 (0.00000) |
| 9 | 4 people | Iafoss, Khoi Nguyen, Theo Viel, Hans Yang | 0.74835 | 311 (0.00000) |
| 10 | [ods.ai] Beyer Dynamic 770 Pro | Marios Michailidis (KazAnova), Alexander Ponomarchuk, ZFTurbo, YuryBolkonsky | 0.74399 | 394 (0.00000) |

Stage-1 public scores from writeups: 4th "public 0.752 (3rd)"; 6th "public LB 0.742"; 8th "12th position on the public leaderboard with a lwlrap .738" (inference kernel).

### All published writeups (20 writeups found)

| Rank | Team | URL | Key idea |
|---|---|---|---|
| 1 | Ruslan Baikulov | discussion/95924 (writeups/ruslan-baikulov-1st-place-solution-released-on-a-g); README github.com/lRomul/argus-freesound | Aux-skip-attention CNN on log-mel + deltas, SpecAugment, mixup, SigmoidConcatMixer, hand relabelling of low-score curated clips, Lsoft loss on noisy, MLP stacking + geometric mean |
| 2 | the art of ensemble | discussion/97815 (writeups/the-art-of-ensemble-2nd-place-solution); code github.com/qrfaction/2nd-Freesound-Audio-Tagging-2019 (post links "1st-Freesound-..." name) | 9-layer CNN with max-pool on one axis / avg-pool on the other, kapre mel layer, global frame features, noisy pretraining, NN stacker with per-class weights |
| 3 | Dmytro Danevskyi | discussion/97926 (writeups/dmytro-danevskyi-3rd-place-solution); code github.com/ex4sperans/freesound-classification | Shallow 2D (mel) and 1D (STFT) CNNs, frequency-encoding channel, LSEP rank loss, OR-mixup, audio-effect augmentation, iterative noisy-set pseudo-labelling |
| 4 | [kaggler-ja/AIMS] OUmed | discussion/96440 (writeups/kaggler-ja-aims-oumed-4th-solution-multitask-learn); code github.com/OsciiArt/Freesound-Audio-Tagging-2019; DCASE2019_Akiyama_94_t2.pdf | ResNet34 (log-mel) + EnvNet-v2 (waveform), multitask heads for curated vs noisy, sharpened soft pseudo-labels, varied time windows |
| 5 | Janek Ebbers | code + README github.com/fgnt/upb_audio_tagging_2019; DCASE 2019 workshop paper DCASE2019Workshop_Ebbers_54.pdf | CRNN with mixup, frequency warping, time and frequency masking; later MTL ensembles |
| 6 | Miguel Pinto | discussion/96680 (writeups/miguel-pinto-6th-place-solution-fastai); blog link.medium.com/Kv5kyHjcIX; code github.com/mnpinto/audiotagging2019 | fastai xresnets on 256x256, flips as new labels (320 labels), loss only on not-yet-solved samples, ~3,500 good noisy samples |
| 7 | [kaggler-ja] Shirogane | discussion/97812 (writeups/kaggler-ja-shirogane-7th-place-solution-with-comme); kernel kaggle.com/hidehisaarai1213/freesound-7th-place-solution | sox-augmented copies, "Strength Adaptive Crop", InceptionV3 + custom CNN, noisy warm-up then curated fine-tune |
| 8 | Eric Bouteillon | discussion/95382 (writeups/eric-bouteillon-8th-place-solution-specmix-and-war), discussion/96446; code github.com/ebouteillon/freesound-audio-tagging-2019; DCASE2019_Bouteillon_27_t2.pdf | "warm-up pipeline" (noisy pretrain, curated fine-tune, noisy semi-supervised) and SpecMix augmentation |
| 9 | 4 people | discussion/95409 (writeups/4-people-9th-place-solution-smaller-and-faster), discussion/97736; kernel kaggle.com/theoviel/9th-place-modeling-kernel; DCASE report attachment | Small fast CNNs, 64 mels at 4 s, noisy pretraining or curated + 5k best noisy |
| 11 | Kuaiyu | discussion/95344 (writeups/kuaiyu-13th-place-solution-public-lb-brief-summary); DCASE2019_Liu_38_t2.pdf | 2D CNN with mixup; title says 13th on public |
| 13 | VFA | discussion/95429 (writeups/vfa-13rd-solution-summary) | Sliding-window CNN predictions fed to an RNN and to RAkEL + ExtraTrees |
| 18 | [ods.ai] Ilya | discussion/97756, discussion/105826 (video youtu.be/m0-JHQeLf3k) | Curated only; 10-conv skip-connection net in fast.ai, 24-model blend with TTA30 |
| 19 | 和你一起虚度时光 (Ren) | discussion/95785 (writeups/my-write-up) | Notes noisy-set domain gaps; built a hand-picked tuning set resembling public test, then did not submit that model ("kind of cheating") |
| 20 | 3x6min | discussion/97829 (writeups/3x6min-semi-supervised-part-of-20th-solution); DCASE2019_Zhang_87_t2.pdf | CVSSP baseline, SpecAugment without warping, time reversal as 80 extra classes, teacher-student semi-supervision |
| 21 | [dsmlkz] Dombra Power | discussion/95347 (writeups/dsmlkz-dombra-power-main-features-of-final-solutio) | Power-0.125 compression instead of log; selected well-predicted noisy subsets; dynamic hop by clip length |
| 28 | Maxwell is observing... | discussion/97804 | Naive solution; class-balanced 5-fold, BCE-LB correlation check |
| 38 | daisukelab | discussion/95323 (writeups/daisukelab-solution-ready-on-the-github); code github.com/daisukelab/freesound-audio-tagging-2019 | Code release of the widely reused preprocessing author |
| 78 | Audio4Fun | discussion/95890 (writeups/audio4fun-96th-place-solution-validation-of-noisy-) | Cluster noisy clips on 7 features, validate with curated model, ~0.02 LB gain |
| 107 | 03:00 AM | discussion/95383 (writeups/03-00-am-155th-place-my-very-first-competition) | First-competition lessons |
| 210 | Robert Bracco | discussion/95202 "627th Place Solution" | First-competition notes; title rank (627th) and API comment rank (210) disagree, UNVERIFIED which is final |

Not found: rank 10 ([ods.ai] Beyer Dynamic 770 Pro). DCASE 2019 results page (dcase.community/challenge2019/task-audio-tagging-results) lists team THUEE (Zhang2019) at private 0.7577, but THUEE is not on the final Kaggle top 10 (UNVERIFIED why).

### Decision log, rank 1: Ruslan Baikulov
Sources: discussion/95924 and the argus-freesound README. No CV or LB numbers are given in either; the lab journal (Google Sheet) was not read.

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | Starting point | "Model from mhiro2's kernel was used as a starting point. After numerous experiments, the original architecture was modified with attention, skip connections, and auxiliary classifiers." |
| Hypothesis | Low-scoring curated clips are mislabelled | "Hand relabeling of the curated dataset samples with a low score" |
| Experiment | Noisy data handling | "Loss: BCE on curated, Lsoft [3] with beta 0.7 on noisy data"; "Use different probabilities for sampling curated and noisy data"; "Training with BCE on noisy samples with a high lwlrap score by previous models" |
| Experiment | Augmentation | SpecAugment "num_mask=2, freq_masking=0.15, time_masking=0.20" at p 0.5; MixUp "was found to be beneficial"; RandomResizedCrop: "Random resize crop helps a lot, but I can't explain why" |
| Evidence | not stated (numbers only in the external lab journal) | |
| Decision | Ensemble | "The geometric mean of 7 first-level models and 3 second-level models was used for the final submission ... Seven first-level models were chosen by enumeration of combinations of training experiments to finding the highest CV score." |

Compute: "2080ti or another GPU with fp16 support and at least 12GB memory", 32 GB RAM; "Mixed precision training with apex.amp allows using batch size 128 with input size 256x128 px". Note the stage-2 bug: this team was 2nd before the re-run fix.

### Decision log, rank 2: the art of ensemble
Source: discussion/97815 and repo README; comments by qrfaction and Gary.

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | Spectrogram axes differ | "we consider that the two axes of the log mel feature have different physical meanings, so the max pooling and average pooling in the model are replaced by one axis using max pooling and the other axis using average pooling." |
| Evidence | "(Our local cv gain a lot from it, but the exact number is forgotten)." Why max on time: "I only considered the physical meaning, ave and max pooling are the results of my experiment." |
| Experiment | Global features | "global feature (128,12) (Split the clip evenly, and create 12 features for each frame. local cv +0.005)" |
| Evidence | Mixup: "mixup (local cv +0.002, lb +0.008)"; "single model CV: 0.89763; ensemble CV: 0.9108" |
| Evidence (failed) | Gary: "SpecAugment didn't work for us." |
| Decision | Noisy pretrain + NN stacker | "train a model only on train_noisy as pretrained model"; stacker "uses localconnect1D to learn the ensemble weights of each class, then use fully connect to learn about label correlation" |

Compute: "64GB of RAM; 1 tesla P100" (README). Note: 1st before the stage-2 fix.

### Decision log, rank 3: Dmytro Danevskyi
Source: discussion/97926 and his comment.

| Step | Content | Quoted sentence |
|---|---|---|
| Observation | Metric is rank-based | "the metric (lwlrap) is not a pure classification metric. Contrary to accuracy or f-score, it is based on ranks." |
| Experiment | LSEP loss | "When I switched to LSEP from BCE, I immediately got approximately 0.015 of improvement, and, as a nice bonus, my models started to converge much faster." |
| Hypothesis | Convs need frequency position | "Spectrograms are not images, Y-axis corresponds to signal frequency ... I used a linear frequency map going from -1 to 1 and concatenated it to input spectrogram as a second channel ... It was no less than 0.005 in terms of local CV score." |
| Experiment | OR-mixup and effects | "I used OR rule for mixing labels ... I tried the original approach with weighted targets on some point and my results got worse."; reverb, pitch, tempo, overdrive "by carefully listening"; "the total improvement I got from these two strategies is about 0.05 or so." |
| Experiment | Noisy data | Grow from best 1k to 5k noisy samples by label agreement, then "discard the labels of the remaining noisy samples and simply used model prediction as actual labels"; CPC "never managed to get good results from it." |
| Evidence | Trajectory | "I started using 1-d CNN ... got 0.65 LB, but then I switched to 2-d CNN and immediately got around 0.7 LB ... reached around 0.72 LB with a single model ... 1-d version ... about 0.705 ... By blending these two I got around 0.73 LB." |
| Decision | "For the final solution, I used 11 models trained with slightly different architectures (1d/2d cnn, rnn/no-rnn), slightly different subsets of the noisy set" |

Compute: GPU STFT/mel and length bucketing let him "predict the first stage test set in only 1 minute by any of my models (5 folds)". Training on 8 to 12 s segments, full-length inference, no TTA. Did not work: chunk shuffling, silence replacement, RNN instead of max-pool ("a bit worse" but useful in the ensemble).

### Other top-10 writeups
- **Rank 4, OUmed.** ResNet34 log-mel (128 mels, hop 347) + EnvNet-v2 waveform. Aug: slicing (4 s best), mixup, frequency masking, gain; "Resizing, warping, time masking and white noise don't work". Labels: multitask heads, "CV lwlrap improved from 0.829 to 0.849 and score on the public LB increased + 0.021"; soft pseudo-labels sharpened at T=2: "CV lwlrap improved from 0.849 to 0.870 ... public LB ... slight (+0.001)", with an admitted possible "indirect label leak" in CV. Failed: "We tried pseudo label, Mean Teacher and MixMatch and all of them are not successful." Inference: full-length beats slicing TTA; padding TTA. Final CV 0.896. Compute: "I did all model training on kaggle kernels."
- **Rank 5, Janek Ebbers.** CRNN; augmentation per DCASE table "mixup, frequency warping, frequency masking, time masking". README: "Our best submitted system achieved 75.5 % lwlrap. Later improvements due to sophisticated ensembling including Multi-Task-Learning led to 76.5 % lwlrap outperforming the winner of the competition." (post-competition; UNVERIFIED on the LB). Training config `curated_reps` 3/5/7 (curated oversampling).
- **Rank 6, Miguel Pinto.** xresnets, 256x256 images; "Mixup sampling from a uniform distribution"; "Horizontal and Vertical Flip as new labels (total 320 labels)"; loss only for samples with F2 < 1 at threshold 0.2; TTA = max over 128-px slices. Two final subs: 2-model avg private 0.74620; 6-model avg private 0.75421. Surprise: "random crops of 128x128 and rescale to 256x256" beat 128x256.
- **Rank 7, Shirogane.** 7 sox-augmented copies (fade, pitch x2, reverb, treble and bass x2, equalize), "4970 * 8 samples"; Strength Adaptive Crop ("CV 0.01 up; LB 0.004~0.005 up"); "The score drops about 0.03~0.04 when learning only the last few seconds"; noisy warm-up "LB : about 0.01 up"; InceptionV3 3ch 0.73865, 1ch 0.73917, CustomCNN 0.73103 private; mean of three 0.75302.
- **Rank 8, Eric Bouteillon.** Warm-up pipeline and SpecMix ("applying frequency replacement and time replacement on inputs and compute a weighted average on targets"); 2-model ensemble (mhiro2 simple CNN + VGG16) on 10 folds; fastai.
- **Rank 9, 4 people.** "Use of small and fast models with optimized architecture"; "Use of 64 mels instead of 128 (sometimes less gives more) with 4s duration"; CV: curated only 0.858, full noisy pretrain 0.866, curated + 15k best noisy 0.865, curated + 5k best noisy 0.872; 32 mels drops to 0.856. Single model (5 folds) trained 7 hours = private 0.72171. Did not work: big ImageNet-style models (DenseNet) at 128 mels reached ~0.70 to 0.717 public and were dropped.

### Per-writeup technique blocks (every writeup, from each team's own text)

Sources read for this group: t95924, t97815, t97926, t96440, t96680, t97812, t95382, t96446, t95409, t97736, t95344, t95429, t97756, t105826, t95785, t97829, t95347, t97804, t95323, t95890, t95383, t95202 (forum, comments capped at 1500 chars, no raw files present); gh/lRomul.md (argus-freesound README; gh/lRomul_argus-freesound.md is an empty file), gh/qrfaction_2nd-..., gh/ex4sperans_..., gh/OsciiArt_..., gh/fgnt_upb_audio_tagging_2019.md, gh/mnpinto_..., gh/ebouteillon_..., gh/daisukelab_freesound-audio-tagging-2019.md (fetched for this pass); web/d19_Ebbers_ws.txt (DCASE2019 workshop paper Ebbers_54, fetched), web/d19_Liu_38.txt (Kuaiyu tech report, fetched), web/d19_Zhang_87.txt (3x6min tech report, fetched), web/d19_Bouteillon_27.pdf (fetched, not needed beyond README, not read in full). Not read: Akiyama_94 tech report (4th), 9th-place DCASE attachment, all Kaggle kernels linked from posts, rank 1 lab journal (Google Sheet), rank 6 Medium blog, rank 18 video.

Context for every block: stage-1 public LB used ~1/4 of test; private LB is a stage-2 kernel re-run on a ~3x larger hidden test set; a dataset-versioning bug forced a re-run that reshuffled the top (rank 1 and rank 2 swapped). "Public" numbers below are stage-1 public LB; "private" are final.

#### Rank 1, Ruslan Baikulov (discussion/95924; README github.com/lRomul/argus-freesound)
- **Front end:** log-scaled mel-spectrogram, preprocessing "inspired by the daisukelab's data preprocessing notebook". Exact config: `sampling_rate = 44100`, `hop_length = 345 * 2` (690), `fmin = 20`, `fmax = sampling_rate // 2`, `n_mels = 128`, `n_fft = n_mels * 20` (2560), `min_seconds = 0.5`. Crop: 256 frames on the time axis (`PadToSize(256)` then `RandomCrop(256)`); short clips padded either by `mode='wrap'` ("Reapeat small clips") or `mode='constant'` ("Pad with a minimum value"), p=0.5 each. Extra channels: "librosa.feature.delta with order 1 and 2 for creating 2 additional channels then divide by 100" (so 3-channel input). Model input "256x128 px".
- **Model / backbone:** "Model from mhiro2's kernel was used as a starting point. After numerous experiments, the original architecture was modified with attention, skip connections, and auxiliary classifiers" (named AuxSkipAttention in the README figure). Depth, width and params not stated in text (architecture is only in an image, not read). No pretrained weights (competition rule).
- **Head / pooling:** attention plus auxiliary classifiers; exact pooling not stated in text.
- **Label handling:** "Hand relabeling of the curated dataset samples with a low score"; "Training on hand relabeled curated samples with a low lwlrap score by previous models"; "Training with BCE on noisy samples with a high lwlrap score by previous models"; "Use different probabilities for sampling curated and noisy data" (probabilities not stated). Folds: "5 random folds" (`make_folds.py`). Author on relabelling rules: "Yes, but only train data".
- **Loss:** "BCE on curated, Lsoft [3] with beta 0.7 on noisy data"; [3] = Fonseca et al., "Learning Sound Event Classifiers from Web Audio with Noisy Labels", arXiv:1901.01189.
- **Augmentation:** PadToSize wrap/constant (p 0.5/0.5); RandomCrop 256; RandomResizedCrop `scale=(0.8, 1.0), ratio=(1.7, 2.3)` at prob 0.33 ("Random resize crop helps a lot, but I can't explain why"); SpecAugment `num_mask=2, freq_masking=0.15, time_masking=0.20` at p 0.5; MixUp ("was found to be beneficial"; alpha not stated); SigmoidConcatMixer ("produces a merged sample with a smooth (sigmoid-based) transition from one audio-clip to another over time").
- **Training schedule:** Adam, initial LR 0.0009; ReduceLROnPlateau patience 6, factor 0.6; "Mixed precision training with apex.amp allows using batch size 128"; epochs not stated. Hardware: "32GB of RAM", "2080ti or another GPU with fp16 support and at least 12GB memory". Framework: Argus (PyTorch). Kernel build system packs the project into one script (idea from Mercari 1st place).
- **Pseudo-labelling / distillation / semi-supervised:** no pseudo-labels as such; noisy-sample selection by previous models' per-sample lwlrap (see Label handling).
- **Inference:** "The geometric mean of 7 first-level models and 3 second-level models"; second level = "MLPs trained with different hyperparameters"; "Seven first-level models were chosen by enumeration of combinations of training experiments to finding the highest CV score." TTA and runtime not stated.
- **Reported effect of each technique (CV/LB):** no CV or LB numbers in post or README; the author points to the lab journal sheets "Train 3" (final lvl1 models) and "Stacking" (not read). Final private 0.75980 (bank); Iafoss notes they were high on the withdrawn private LB.
- **What did not work:** not stated in the read sources.

#### Rank 2, the art of ensemble (discussion/97815; README github.com/qrfaction/2nd-Freesound-Audio-Tagging-2019, post links a "1st-Freesound-..." URL)
- **Front end:** "log mel (441,64) (time,mels)"; kapre Melspectrogram layer inside the network: `n_dft=1024, n_hop=cfg.stride, sr=44100, n_mels=64, power_melgram=2, return_decibel_melgram=True`, filterbank not trainable ("We use it to search the hyperparameter of log mel end2end"); `cfg.stride` value not stated (a commenter reports it is missing from config.py). Preprocess: "audio clips are first trimmed of leading and trailing silence"; "random select a 5s clip". Extra inputs: "global feature (128,12)" (clip split into 128 steps, per step mean, std, range and 9 percentiles [0,1,25,30,50,60,75,99,100]) and "length".
- **Model / backbone:** "Our main model is a 9-layer CNN"; pooling inside the net replaced "by one axis using max pooling and the other axis using average pooling" (code: AveragePooling2D on axis 1, MaxPool2D on axis 2); "se block (several of our models use se block)"; "highway + 1*1 conv". Keras 2.1.5 / TF 1.11. Params not stated.
- **Head / pooling:** "global pooling: pixelshuffle + max pooling in time axes + ave pooling in mel axes".
- **Label handling:** "label smoothing" (value not stated). Folds: iterative_stratification in requirements (fold count not stated).
- **Loss:** not stated for the CNN; stacker compiled with binary_crossentropy.
- **Augmentation:** mixup; "random select 5s clip + random padding".
- **Training schedule:** not stated (epochs, LR, batch). Hardware "64GB of RAM; 1 tesla P100".
- **Pseudo-labelling / distillation / semi-supervised:** "train a model only on train_noisy as pretrained model" (noisy pretraining, then presumably curated fine-tune; fine-tune not described explicitly).
- **Inference:** "3TTA"; NN stacker "uses localconnect1D to learn the ensemble weights of each class, then use fully connect to learn about label correlation, using some initialization and weight constraint tricks" (LocallyConnected1D init to last model weight 1, norm constraint; Dense(80) identity init; `x - 1.6`, tanh, `(x+1)*0.5`; Nadam). Number of base models not stated.
- **Reported effect of each technique (CV/LB):**
  - single model "CV: 0.89763"; "ensemble CV: 0.9108".
  - max/avg split pooling: "Our local cv gain a lot from it, but the exact number is forgotten".
  - global feature: "local cv +0.005".
  - mixup: "local cv +0.002, lb +0.008".
- **What did not work:** teammate Gary on the rank-1 thread: "SpecAugment didn't work for us."

#### Rank 3, Dmytro Danevskyi (discussion/97926; README github.com/ex4sperans/freesound-classification)
- **Front end:** two families: 2D CNN on mel spectrograms (README example `--features=mel_2048_1024_128`, i.e. n_fft 2048, hop 1024, 128 mels, as encoded in the flag name; `--max_audio_length=15`) and 1D CNN on "raw STFT representations with relatively small window size like 256, so it's only 5 ms per frame or so". Frequency encoding: "a linear frequency map going from -1 to 1 and concatenated it to input spectrogram as a second channel". STFT and mel computed on GPU. Training crops "from 8 to 12 seconds".
- **Model / backbone:** "relatively shallow and consist of 10-12 convolutional layers (or 5-6 resnet blocks) with a small number of filters"; README flags `--num_conv_blocks=5|6 --conv_base_depth=50|100 --growth_rate=1.5`. Some models replace max pooling with an RNN.
- **Head / pooling:** "global max pooling after each block (typically starting from the first or second block) and then concatenating maxpool outputs from each layer to form the final feature vector which then goes to a 2-layer fully-connected classifier"; author: "not exactly deep supervision in its original form, rather just something loosely inspired by it". Output dropout 0.5 to 0.7 in README examples.
- **Label handling:** 5 folds (`--n_folds=5`); noisy set handled by iterative selection then pseudo-labels (below).
- **Loss:** LSEP (arXiv 1704.03135), "a soft version of pairwise rank loss", chosen because lwlrap "is based on ranks".
- **Augmentation:** MixUp with "OR rule for mixing labels ... because a mix of two sounds still allows you to hear both" (`--p_mixup=0.5`); audio effects "reverb, pitch, tempo and overdrive", parameters chosen "by carefully listening" (`--p_aug=0.75`); augmentations switched off near the end (`--switch_off_augmentations_on=90` of 100, 140 of 150).
- **Training schedule:** Adam, `--lr=0.003`, `--scheduler=1cycle_0.0001_0.005`, batch 20, epochs 20 (basic) / 100 (augmented) / 150 (with noisy), weight decay 0. Hardware not stated.
- **Pseudo-labelling / distillation / semi-supervised:** "iterative pseudolabeling": curated-only model predicts noisy set, "chose best 1k in terms of the agreement between the predicted labels and actual labels and added these samples to the curated subset with the original labels", repeated with 2k and so on "until I reached 5k best noisy samples"; then "discard the labels of the remaining noisy samples and simply used model prediction as actual labels" (README: "relabelall-replacenan" strategy, samples without predictions discarded). "In total, I trained approximately 20 models using different subsets of the noisy train set". CPC tried: "never managed to get good results from it."
- **Inference:** "I didn't use TTA for inference and used full-length audio instead"; length bucketing to avoid padding; "predict the first stage test set in only 1 minute by any of my models (5 folds)". Final: "a simple average of 11 models trained with slightly different architectures (1d/2d cnn, rnn/no-rnn), slightly different subsets of the noisy set ... and slightly different hyperparameters" (README wording).
- **Reported effect of each technique (CV/LB):**
  - LSEP vs BCE: "I immediately got approximately 0.015 of improvement" (split not stated) and faster convergence.
  - frequency encoding channel: "no less than 0.005 in terms of local CV score".
  - OR-mixup + audio effects together: "about 0.05 or so" (split not stated).
  - trajectory (public LB): 1-d CNN 0.65; 2-d CNN ~0.7; improved 2-d single model ~0.72; retrained 1-d ~0.705; blend ~0.73.
- **What did not work:** weighted-target mixup ("my results got worse"); chunk shuffling and replacing parts with silence ("didn't make my models better"); RNN instead of max pooling ("a bit worse", kept for ensemble diversity); CPC.

#### Rank 4, [kaggler-ja/AIMS] OUmed (discussion/96440; code github.com/OsciiArt/Freesound-Audio-Tagging-2019)
- **Front end:** log-mel "128 mels", "128 Hz (347 STFT hop size)"; "Log-mel is converted from power to dB after all augmentations applied. Thereafter, it is normalized by the mean and standard deviation of each data." Crops: log-mel slices 2/4/8 s (256/512/1024 frames), "4 seconds scores the best"; waveform slices 1.51/3.02/4.54 s (66,650 / 133,300 / 200,000 samples), "4.54 seconds scores the best".
- **Model / backbone:** "ResNet34 with log-mel"; "EnvNet-v2 with waveform". Earlier ResNet18 tried. Pretrained ImageNet weights not used (README "pretrained weights" are their own trained models).
- **Head / pooling:** multitask module per subset: "FC(1024)-ReLU-DropOut(0.2)-FC(1024)-ReLU-DropOut(0.1)-FC(80)-sigmoid", one head for curated, one for noisy, shared encoder.
- **Label handling:** MTL because "the curated data and noisy data are labeled in a different manner, therefore treating them as the same one makes the model performance worse"; loss weight curated:noisy "1:1". Folds: 5-fold CV.
- **Loss:** ResNet: sigmoid + BCE; EnvNet: "(sigmoid and binary crossentropy) or (SoftMax and KL-divergence)"; SSL branch: MSE with weight 20.
- **Augmentation:** log-mel: slicing, MixUp, frequency masking, gain; "Additional slicing": shorten to "25 - 100% of the basic slicing-length" then zero-pad back. Waveform: slicing, MixUp, gain, scaling. Parameters not stated.
- **Training schedule:** ResNet: Adam, "Cyclic cosine annealing (1e-3 -> 1e-6)"; EnvNet: SGD, cyclic cosine "(1e-1 -> 1e-6)"; snapshot ensemble over cycles. "I did all model training on kaggle kernels."
- **Pseudo-labelling / distillation / semi-supervised:** soft pseudo-labels on the noisy set from a trained model (snapshot ensemble over all folds and cycles), "sharpened by sharpening function proposed by MixMatch"; temperature tried 1, 1.5, 2, "2 was the best".
- **Inference:** full-length prediction beats slicing TTA ("important components for classification is concentrated on the beginning part"); "padding augmentation is effective TTA" (zero-pad both sides with various lengths, average). Ensemble of 6: #1 ResNet34 slice=512 MTL; #2 ResNet34 slice=512 MTL SSL; #3 ResNet34 slice=1024 MTL; #4 EnvNet-v2 slice=133,300 MTL sigmoid; #5 EnvNet-v2 slice=133,300 MTL SoftMax; #6 EnvNet-v2 slice=200,000 MTL SoftMax; cycles, padding lengths and weights "chosen based on CV".
- **Reported effect of each technique (CV/LB):**
  - MTL: "CV lwlrap improved from 0.829 to 0.849 and score on the public LB increased + 0.021".
  - soft pseudo-labels: "CV lwlrap improved from 0.849 to 0.870 ... on the public LB, improvement in score was slight (+0.001)"; possible "indirect label leak" in CV; as ensemble member "+0.003 on the public LB".
  - single-model CV: #1 0.868, #2 0.886, #3 0.862, #4 0.815, #5 0.818, #6 0.820; #1+#3 0.876; #1+#2+#3 0.890; #4+#5+#6 0.836; submission 1 (all six) 0.896; submission 2 (no pad TTA) 0.895.
  - public LB log (CV / public): ResNet18 slice=256 0.819/0.669; ResNet34 0.819/0.676; ResNet18+MTL 0.824/0.690; ResNet34 MTL snapshot 1-4 0.853/0.715; +gain, snapshot 1-8 0.862/0.718; +EnvNet 0.867/0.720; slice=512 (#1) 0.860/0.731; #1+EnvNet 0.866/0.735; +padding 0.874/0.737; #1+#2+#4+#5+#6 0.887/0.743; +padding TTA 0.893/0.746; +#3 0.896/0.752.
  - final: "public 0.752 (3rd)/private 0.75787 (4th before pending)".
- **What did not work:** "Resizing, warping, time masking and white noise don't work"; "We tried pseudo label, Mean Teacher and MixMatch and all of them are not successful" (online label generation "tends to collapse"). OsciiArt on rank 7 thread: "Resizing sometimes makes a female voice like a male voice and vice versa."

#### Rank 5, Janek Ebbers (README github.com/fgnt/upb_audio_tagging_2019; DCASE2019 workshop paper DCASE2019Workshop_Ebbers_54, read)
- **Front end:** STFT "frame length of 40 ms (1764 samples) and a hop size of 20 ms (882 samples) on the provided 44.1 kHz audio signals without resampling"; "128 log-mel-band-energy features with fmin=50 Hz and fmax=16 kHz"; global mean/std normalisation. Whole variable-length sequences (no fixed crop). Noisy clips pre-split at a random point r~U(0.1, 0.9) of their length into two excerpts (lengths roughly 1 s to 13.5 s), done three times to make "splits 0-2"; each excerpt copies the parent tags.
- **Model / backbone:** CRNN (Table 1): 2D CNN of 5 blocks (2xConv2d(16), pool 2x2; 2xConv2d(32), pool 2x2; 2xConv2d(64), pool 2x2; 2xConv2d(128), pool 2x1; Conv2d(256), pool 2x1), 3x3 kernels with BatchNorm+ReLU; reshape; 3xConv1d(256) kernel 3; 2xGRU(256). Params not stated.
- **Head / pooling:** "Only the last output vector of each sequence" from the GRU; fc ReLU 256; fc sigmoid 80.
- **Label handling:** curated repeated an integer number of times per epoch (`curated_reps` 3/5/7) to set noisy-label rate R = M_noisy / M_total (0.56, 0.64, 0.75 etc). Minibatch sampling: no example padded >20%, no two examples with the same events in a batch. Submission used relabelling: 15 models (3 splits x 5 folds, R=0.5) averaged on noisy excerpts, per-event threshold "yielding the best error rate", excerpts with no active event discarded. Post-challenge MTL (separate curated/noisy classifier layers, adopted "from the winning team" of DCASE i.e. Akiyama).
- **Loss:** BCE against n-hot targets.
- **Augmentation:** mixup on waveforms with probability 2/3, superposition (not weighted average): partner length <= 1.1x base, may lengthen up to 30 s, normalise to base max, random gain per signal (lambda_m = a_m^(2b_m - 1), a~U(1,2), b~Bernoulli(1/2)); targets combined as union n-hot. Frequency warping replaces SpecAugment time warp: cutoff f_c ~ Exponential(0.5F), factor alpha = (1+u)^(2s-1), u~Exp(0.07), s~Bernoulli(1/2). Frequency masking H~U(0, 16). Time masking W~U(0, min(70, 0.2N)).
- **Training schedule:** batch 16; Adam, LR 3e-4; 200K iterations; gradient clip 15; SWA over last 50K iterations every 1K, then BN stats recomputed on unaugmented data ("no need for held-out data"). Hardware not stated. Framework padertorch, sacred.
- **Pseudo-labelling / distillation / semi-supervised:** the relabelling above (hard thresholds, ensemble-generated).
- **Inference:** average of output scores across models; submitted ensembles of 3 to 9 models over the 3 splits; post-challenge 27-model ensemble has "total excecution time < 2 h using CPU".
- **Reported effect of each technique (CV/LB):** (all "evaluated on the private test set", late submissions, single model on split 0)
  - no augmentation 0.611; + mixup 0.665; + frequency warping 0.701; + frequency and time masking 0.721.
  - label handling (R / lwlrap): curated only 0.00 / 0.687; provided labels 0.56 / 0.721; relabeled 0.62 / 0.722; MTL 0.56 / 0.724.
  - ensembles: provided labels 9 models 0.759; relabeled 3 models 0.746 (submitted), 6 models 0.755 (submitted, "Our best submitted system achieved 75.5 %"), 9 models 0.757; MTL 9 models 0.759; all 27 models 0.765 (post-competition, README "outperforming the winner of the competition"; not on the official LB).
- **What did not work:** "neither relabeling nor multi-task learning individually improve performance over the provided labels" in ensembles; "particular consideration of the label noise did not prove effective in our case". Time warping worse than frequency warping (no number).

#### Rank 6, Miguel Pinto (discussion/96680; code github.com/mnpinto/audiotagging2019; Medium blog not read)
- **Front end:** mel spectrograms saved as PNGs using daisukelab's code (parameters not stated); "random crops of 128x128 and rescale to 256x256" (`--base_dim 128 --SZ 256`).
- **Model / backbone:** fastai xresnets: xresnet18ssa, xresnet34ssa (simple self-attention), xresnet34, xresnet50; no pretraining.
- **Head / pooling:** fastai default; self-attention variant (`ssa`). Not further stated.
- **Label handling:** "Horizontal and Vertical Flip as new labels (total 320 labels)"; "Compute loss only for samples with F2 score (with a threshold of 0.2) less than 1" (`--f2cl 1`; daisukelab calls it curriculum learning); "~3500 'good noisy samples' used the same way as curated data" (selection rule not stated in read sources). Final models trained on all data (`--fold_number -1`).
- **Loss:** BCELoss or FocalLoss (both in the ensemble).
- **Augmentation:** "Mixup sampling from a uniform distribution" (lambda ~ U, "combining clips seems more natural than combining regular pictures", not compared to Beta); flips (as new labels); "max_zoom=1.5 works".
- **Training schedule:** fastai one-cycle, max LR 0.01 (default), batch 64, epoch = 1000 batches (`--epoch_size`), 60 to 90 epochs per run; xresnet50 run split 2x65 epochs "to accommodate for the 9h run-time limit of Kaggle kernels". All experiments on Kaggle kernels.
- **Pseudo-labelling / distillation / semi-supervised:** none beyond the good-noisy subset.
- **Inference:** "Slice clips each 128px in the time axis (no overlap), generate predictions for each slice and compute the max for each class." Final sub 1: 2-model average; sub 2: 6-model average (xresnet18ssa focal, xresnet34ssa focal, xresnet18ssa BCE, xresnet34ssa BCE, xresnet34 focal, xresnet50 BCE).
- **Reported effect of each technique (CV/LB):**
  - sub 1: public 0.742, private 0.74620; sub 2: public 0.742, private 0.75421.
  - post-competition ablation (two runs each, private): Focal: xresnet18ssa [0.74211, 0.74695], xresnet34ssa [0.74545, 0.74875], xresnet50 [0.73966, 0.74062]; BCE: xresnet18ssa [0.73824, 0.73956], xresnet34ssa [0.74378, 0.74567].
  - flips-as-labels gain: "I'm not sure how much it did improve".
- **What did not work:** 128x256 crops rescaled to 256x256 were worse than 128x128 crops ("I was expecting the opposite").

#### Rank 7, [kaggler-ja] Shirogane (discussion/97812; kernel kaggle.com/hidehisaarai1213/freesound-7th-place-solution not read)
- **Front end:** fixed image size "128 * 128" (mel parameters not stated in post); random crop; "Strength Adaptive Crop": "crop the place where the total of db is high preferentially".
- **Model / backbone:** "InceptionV3 3ch", "InceptionV3 1ch", "CustomCNN" ("carefully designed to the characteristics of the sound", details only in kernel).
- **Head / pooling:** not stated.
- **Label handling:** "4970 * 8 samples without leaks" (augmented copies kept in the same fold); folds not stated.
- **Loss:** not stated.
- **Augmentation:** offline sox copies x7: fade, pitch x2, reverb, treble & bass x2, equalize. In-batch: random erasing or coarse dropout, horizontal flip, mixup, RandomResizedCrop (InceptionV3 only). Parameters not stated.
- **Training schedule:** Stage 1 pretrain on noisy ("warm-up"); Stage 2 fine-tune on curated; Stage 3 (Inception only) continue from stage-2 best "without random resized crop". TTA used on validation to pick epochs because RandomResizedCrop makes val score fluctuate.
- **Pseudo-labelling / distillation / semi-supervised:** none stated.
- **Inference:** "(Inception 3ch + Inception 1ch + CustomCNN) / 3".
- **Reported effect of each technique (CV/LB):**
  - random crop vs first 2 s: "a little better cv" (no number).
  - training on last few seconds only: "The score drops about 0.03~0.04".
  - Strength Adaptive Crop: "CV 0.01 up; LB 0.004~0.005 up".
  - noisy warm-up: "LB : about 0.01 up".
  - singles (public / private): Inception 3ch "0.724 over" / 0.73865; Inception 1ch ?? / 0.73917; CustomCNN "0.720 over" / 0.73103; ensemble private 0.75302.
- **What did not work:** RandomResizedCrop in the last Inception stage ("lwlrap goes up without random resized crop").

#### Rank 8, Eric Bouteillon (discussion/95382, discussion/96446; README github.com/ebouteillon/freesound-audio-tagging-2019)
- **Front end:** trim leading/trailing silence "(threshold of 60 dB)"; 128-band mel, 44.1 kHz, hop 347, n_fft 2560, 20 Hz to 22,050 Hz; normalise mean 0 variance 1; duplicated to 3 channels; input 128x128x3 (128 frames ~ 2 s). Preprocessing from daisukelab notebooks.
- **Model / backbone:** "CNN-model-1" (mhiro2 simple CNN): 8x [3x3 conv-BN-ReLU] with 64,64,128,128,256,256,512,512 channels; plus VGG-16 with BN. Version 1 (submitted) = both; versions 2/3 = CNN-model-1 only (Judges' award).
- **Head / pooling:** "concat(AdaptiveAvgPool2d + AdaptiveMaxPool2d)", Flatten-1024-BN-Dropout 25%, Dense-512-ReLU-BN-Dropout 50%, Dense-80.
- **Label handling:** 10-fold CV; noisy selection by warm-up stages (below); author warns "not leaking data between folds and stages".
- **Loss:** not stated.
- **Augmentation:** SpecMix: frequency replacement (f ~ U up to F, band copied from another sample) and time replacement (t ~ U(0, T)) from the same partner sample, target = weighted average by pixel share; mixup applied before SpecMix ("up to four samples are involved"); zoom and crop (random zoom 1 to 1.05, p 75%); lighting/contrast (p 75%). F and T values not stated.
- **Training schedule:** batches of 128; 10 folds; fastai 1.0.51, PyTorch 1.0.1; RTX 2080 Ti, 24 GB RAM. Warm-up pipeline: Stage 1 model1 from scratch on noisy only; Stage 2 model2 on curated initialised from model1; Stage 3 model3 on curated + noisy samples with geometric mean of (lwlrap1, lwlrap2) >= 0.5, "maximum of 5 samples per fold and per label", init from model2; Stage 4 model4 on curated + noisy with lwlrap3 == 1, init from model3.
- **Pseudo-labelling / distillation / semi-supervised:** the stage 3/4 selection (labels kept, samples filtered).
- **Inference:** sliding windows of 128 frames (2 s), overlapping, averaged per clip; ensemble of model2+model3+model4 per architecture, 2 architectures x 10 folds ("use 2 different models (3 warm-up, 10 folds)"); budget: public test in under 1,000 s so the ~3x private set fits in ~3,000 s with 20% margin; in-memory CSV list and no PIL for speed.
- **Reported effect of each technique (CV/LB):**
  - CNN-model-1, 10-fold CV lwlrap noisy / curated / public LB: model1 0.65057 / 0.41096 / N/A; model2 0.38142 / 0.86222 / 0.723; model3 0.56716 / 0.87930 / 0.724; model4 0.57590 / 0.87718 / 0.724; ensemble of stages public 0.733.
  - CNN-model-1 + VGG-16 (version 1): public ".738" (12th public); private 0.75190 (bank).
  - mixup before SpecMix: "+0.001"; zoom and crop: "+0.001".
- **What did not work:** not stated.

#### Rank 9, 4 people (discussion/95409, discussion/97736; kernel kaggle.com/theoviel/9th-place-modeling-kernel and DCASE report attachment not read)
- **Front end:** "64 mels instead of 128 ... with 4s duration"; input "64x256x1"; FFT window 1920 ("did not see a significant difference"); normalisation by per-image and global train statistics (both used, global best CV); preprocessing as daisukelab kernel. Stage-1 big models used 256x512 inputs upscaled 2x.
- **Model / backbone:** mhiro2 simple CNN as base (0.855 CV) modified with dense connections inside conv blocks and concat pooling: M1 (0.868 CV), M2 (pyramidal pooling on blocks 2 to 4, slightly worse than M1), M3 (5 blocks + pyramidal pooling, 0.872 CV). ConvBlock code: conv1, then conv2 on concat(x, x1), then avg_pool 2.
- **Head / pooling:** concat pooling; pyramidal pooling in M2/M3; Multisample Dropout in some models.
- **Label handling:** noisy strategies: full-noisy pretraining, or curated + most confident noisy (5k or 15k) pretraining, each followed by curated-only fine-tune; "most confident labels are identified based on a model trained on curated data". No class balancing ("we did not use any special consideration for any classes"). 5 folds.
- **Loss:** not stated.
- **Augmentation:** MixUp on all samples (alpha 1.0 in stage 1, 0.4 in stage 2; "sounds are transparent"); SpecAugment "2 masks for frequency and time with the coverage range between zero and 0.15 and 0.3".
- **Training schedule:** pretrain: one cycle cosine annealing with warm-up, max LR 0.001, 50 to 70 epochs; fine-tune: ReduceLROnPlateau "several times to alternate high and low lr"; PyTorch; 1 to 2 hours per fold, 6 to 9 hours per model; almost all on Kaggle.
- **Pseudo-labelling / distillation / semi-supervised:** confident-noisy selection only.
- **Inference:** 8TTA; each 5-fold model "1-1.5 min"; ensemble of 15 models.
- **Reported effect of each technique (CV/LB):**
  - CV: curated only 0.858; full noisy pretrain 0.866; curated + 15k best noisy 0.865; curated + 5k best noisy 0.872.
  - 32 mels: "drops to 0.856"; 4 conv blocks to 5 (without pyramid): 0.865.
  - MixUp "0.01-0.015 CV boost"; SpecAugment "about 0.005 CV boost"; Multisample Dropout "decreased CV by ~0.002".
  - DenseNet121 in same pipeline 0.836 CV (needs 256x512 for 0.85+); stage-1 DenseNet public: single fold 0.67-0.68, 4 folds ~0.70, 4-model ensemble 0.717.
  - best single model public 0.715; ensemble public 0.739; released single model (5 folds, 7 h) private 0.72171.
- **What did not work:** time stretching ("lower model performance"); horizontal flip ("decreased CV"); 7x7 first conv + pooling; ResNet/ResNeXt/CBAM ResNeXt/NasNet worse than DenseNet in stage 1; switching the best setup back to 128 mels gave no improvement.

#### Rank 11, Kuaiyu (discussion/95344, title "13th place solution [public LB]"; DCASE2019_Liu_38_t2 tech report, read)
- **Front end:** silence removal (60 dBFS), zero-padding short clips at both ends; mel 44,100 Hz, 128 bands, "hop size 347*duration to make 128 frames", Hamming window; standardised mono converted to 3 channels 128x128x3. PCEN compared: "did not show improvement than log mel".
- **Model / backbone:** InceptionV3 trained on curated only; "cnn-8" (4 blocks of 2x [3x3 conv-BN-ReLU] 64/128/256/512 with 2x2 avg pooling) trained on curated + noisy. Also tried ResNet18/34/50, CNN10, AlexNet, VGG.
- **Head / pooling:** cnn-8: channel average then linear layer to 80.
- **Label handling:** noisy labels via weighted loss (`weighted_cross_entropy_with_logits`); compared bootstrapping (Reed et al.) and batch-wise loss masking (Jeong and Lim, DCASE 2018). 5-fold CV.
- **Loss:** BCE; weighted sigmoid cross-entropy for curated+noisy model.
- **Augmentation:** mixup, lambda ~ Beta(1.0, 1.0) per pair; RandomResizedCrop (forum: "cannot be explained for audio with a better lb increase").
- **Training schedule:** Adam, CosineAnnealing; forum: "cycliclr and cosineannealing do not show much difference".
- **Pseudo-labelling / distillation / semi-supervised:** MixMatch adapted to sigmoid loss (failed, below).
- **Inference:** 5-fold averaging, TTA; geometric mean of the two models with different weights.
- **Reported effect of each technique (CV/LB):** (public LB)
  - InceptionV3 curated: single 0.691, 5-fold average 0.713 (tech report Table 3 lwlrap 0.78 / LB 0.713).
  - cnn-8 curated+noisy, 5-fold average 0.678.
  - geometric average of the two: "0.73+" (report: 0.734 within kernel limit, best 0.737); geometric beat arithmetic "about 0.002 higher".
  - noisy-label methods on cnn-8 (Table 2): BCE 0.669; bootstrapping (0.3) 0.658; loss masking (0.8) 0.666; weighted CE (0.7) 0.678 (report: "+0.009"); MixMatch 0.602.
  - mixup: "about 0.01 increase in LB".
  - CV and TTA: "about 0.05 increase for the primary single model".
  - Table 3 third row (InceptionV3 on curated+noisy, lwlrap 0.56, LB 0.691) row pairing UNVERIFIED (pdftotext column order ambiguous).
- **What did not work:** SpecAugment ("no increase"); MixMatch ("a much lower LB"); shallow CNNs (AlexNet, VGG) "all with low local lwlrap"; PCEN not shown to help.

#### Rank 13, VFA (discussion/95429, slide summary)
- **Front end:** "Raw audio to log mel"; sliding window size 224 frames ("about 5 sec"), fixed step 21.
- **Model / backbone:** DenseNet 121 CNN on windows; then an RNN over per-window class probabilities; and RAkEL-d + ExtraTrees over the same temporal predictions.
- **Head / pooling:** second stage consumes "the probability predicted by the CNN" with shape (n_data, n_windows, n_class) ("it was the best to just feeding the temporal probability").
- **Label handling:** CNN first on curated only; noisy windows predicted, RNN gives pseudo-labels; "Average pseudo labels with original noisy labels by 0.75:0.25" (searched 1.0, 0.9, 0.8, 0.7); then CNN retrained on all data.
- **Loss:** not stated.
- **Augmentation:** SpecAugment, Mixup (parameters not stated).
- **Training schedule:** "CLR + SWA + Snapshot ensemble".
- **Pseudo-labelling / distillation / semi-supervised:** the 0.75:0.25 soft blend above.
- **Inference:** average of RNN output and RAkEL-d + ExtraTrees output; smaller step "becomes better, but the inference time is longer".
- **Reported effect of each technique (CV/LB):** no numbers given.
- **What did not work:** "I intensively tried SSL approach such as ICT, but it did not work."

#### Rank 18, [ods.ai] Ilya (discussion/97756; discussion/105826 is a video link, video not watched)
- **Front end:** "raw data -> augmentation (random shift + random noise) -> 4 versions of augmented spectrograms for every sample"; spectrogram parameters not stated.
- **Model / backbone:** "10 conv layers with skip connections -> 2 fully connected layers"; fast.ai.
- **Head / pooling:** 2 FC layers.
- **Label handling:** "Curated subset only".
- **Loss:** not stated.
- **Augmentation:** waveform random shift, random noise (offline x4); image: zoom, random crop, lighting, warp, cutout.
- **Training schedule:** fast.ai; not further stated.
- **Pseudo-labelling / distillation / semi-supervised:** none.
- **Inference:** "a blend of 24 models (trained on different random subsets) with TTA30".
- **Reported effect of each technique (CV/LB):** none given.
- **What did not work:** not stated.

#### Rank 19, Ren (discussion/95785)
- **Front end:** not stated; windows scanned over each clip.
- **Model / backbone:** "Conv nets" (not specified).
- **Head / pooling:** window "signal-noise ratio" = ratio of top-k activations to the sum of all activations (k not stated).
- **Label handling:** two pseudo-label sets: (1) highest-ratio windows with most confident labels; (2) full clips labelled by averaging activations of highest-ratio windows. Curated + both sets zipped per step, losses computed separately and linearly combined. Notes noisy-set domain gaps (slam = basketball, tap = tap dance, windy surf/waves, much speech in non-human classes) and near-duplicate "Mr. Peanut" curated clips.
- **Loss:** not stated (linear combination of three losses, weights not stated).
- **Augmentation:** mixup, random frequency/time masks.
- **Training schedule:** not stated.
- **Pseudo-labelling / distillation / semi-supervised:** the two window-ratio sets above.
- **Inference:** same window scan and ratio selection; "better than averaging random crops".
- **Reported effect of each technique (CV/LB):** noisy-set methods reached "only .72"; final submitted model public ".723"; a hand-built tuning set "cherry-picked ... that sounds most similar to the public test set" gave a ".76 model" that was NOT submitted ("It is kind of cheating").
- **What did not work:** "many methods to use the noisy set, but with limited success".

#### Rank 20, 3x6min (discussion/97829, author Darkate; DCASE2019_Zhang_87_t2 tech report, read)
- **Front end:** 32 kHz, hop 500 ("64 fps"), 128 mels (report: 1024-point FFT, Hann window); silence trimmed "below max - 55 dB"; random 4 s patches (report: 192 frames); shorter clips "padded repeatedly".
- **Model / backbone:** CVSSP baseline (github qiuqiangkong/dcase2019_task2) "9-layer CNN" (report Table 1: "VGGish network with 8 convolutional layers").
- **Head / pooling:** two heads on the shared backbone: label-cleaning head g (teacher, updated only with curated samples) and classification head h (student); only h kept at inference.
- **Label handling:** time reversal as "80 more classes (binary target with 160 classes in total)"; noisy labels discarded in the semi-supervised stage, replaced by g's pseudo-labels at threshold eta = 0.5 ("Instead of 0.4 ... the difference is minimum"). Method follows Hu et al., ACCV 2018.
- **Loss:** Focal + ArcFace (binary/multilabel ArcFace, s=30, m=0.5) on both heads; ArcFace to "Enlarge the margin between positive and negative, so that the threshold eta becomes less sensitive" and to apply less penalty to wrong pseudo-labels.
- **Augmentation:** SpecAugment without time warping (2 freq masks, 2 time masks, size parameters 0.1 and 0.1); time reversal with p 0.5; mixup alpha 0.4 (curated mixed only with curated so the teacher head is not contaminated).
- **Training schedule:** stage 1 warm-up backbone on noisy set with noisy labels (batch 64; ramp 10 epochs, anneal 90); stage 2 joint, batch 6 curated + 58 noisy, ramp 15, anneal 285; Nadam; LR linear ramp 0 to 0.0035 then cosine to 0.
- **Pseudo-labelling / distillation / semi-supervised:** teacher-student per batch (above).
- **Inference:** "Arithmetic mean on 0.25s sliding window" (hop 16 frames); TTA only for short clips (<= 7 patches) by repeating the window with SpecAugment k extra times (k = 9,5,3,2,2,1,1 for 1 to 7 patches); prediction = average of original-class sigmoid on the patch and reversed-class sigmoid on the time-reversed patch; GPU torchaudio for silence removal and log-mel.
- **Reported effect of each technique (CV/LB):** single model on whole training set 0.712 public; ensemble of 5-CV averaging + 7 fine-tuned public-kernel systems (hop 0.4 s) 0.730 public; that + the single system 0.729 public. ArcFace: faster convergence and "higher local lwlrap when using only curated data" (no number).
- **What did not work:** not stated (ablation without ArcFace not run).

#### Rank 21, [dsmlkz] Dombra Power (discussion/95347, title "[22 on public]")
- **Front end:** "power(0.125) instead of log in Spectrograms"; rate 44100, n_mels {128, 256}, n_fft 2560, hop_length {512, 694, 1024}, fmin 20; "dynamic hop preprocessing: hop choose depending on the length of the sound (min_hop:16, max_hop: 1024)".
- **Model / backbone:** not stated ("7 relatively uncorrelated models").
- **Head / pooling:** not stated.
- **Label handling:** "Selection balanced (or unbalanced) sample of well predicted by current model noisy files (1500, 2500, 5000, 10000). Priority for rarely predicted files on the validation"; class weights in BCE "calculated by the ratio of the number of classes predicted as top1 on validation".
- **Loss:** class-weighted BCE.
- **Augmentation:** "Mixup with beta distribution (0.2, 0.2)".
- **Training schedule:** "Train with different seeds and choosing the best model fold by fold".
- **Pseudo-labelling / distillation / semi-supervised:** noisy subset selection only.
- **Inference:** ensemble of 7 models.
- **Reported effect of each technique (CV/LB):** no numbers; author: "selected noisy (point 2) and mixup (point 4) boost all of our models"; power 0.125 vs log impact unknown.
- **What did not work:** not stated.

#### Rank 28, Maxwell is observing... (discussion/97804)
- **Front end:** remove silent audios, trim silent parts; log-mel SR 44.1 kHz, "FFT window size 80ms, Hop 10ms, Mel Bands 64". Side features: 25 per-frequency statistics (mean, median, std, max, min, skew, mad, kurtosis, abs stats, ratios, quantiles 0.99/0.95/0.1/0.05, first and second difference stats) on the 64-band log-mel, flattened 64x25 = 1600, reduced to 200 MiniBatchKMeans cluster distances (unsupervised).
- **Model / backbone:** MobileNetV2, ResNet50, DenseNet121, each with and without clustered features (6 models).
- **Head / pooling:** not stated (figure only).
- **Label handling:** "80class-balanced 5 folds"; BCE used as validation metric after checking its correlation with lwlrap.
- **Loss:** not stated (BCE implied for validation).
- **Augmentation:** not stated in text (in figure, not read).
- **Training schedule:** not stated in text.
- **Pseudo-labelling / distillation / semi-supervised:** none.
- **Inference:** TTA (details in figure); weighted geometric mean, coefficients optimised on OOF predictions.
- **Reported effect of each technique (CV/LB):** OOF lwlrap on curated (blend coefficient): MobileNetV2 + cf 0.84519 (0.246); MobileNetV2 0.82940 (0.217); ResNet50 + cf 0.84490 (0.149); ResNet50 0.83006 (0.072); DenseNet121 + cf 0.84353 (0.115); DenseNet121 0.83501 (0.201); blend 0.87611 (private 0.72820). Clustered features: "pushed my score about 0.5 ~ 1% in each model".
- **What did not work:** not stated.

#### Rank 38, daisukelab (discussion/95323; README github.com/daisukelab/freesound-audio-tagging-2019, fetched)
- **Front end:** mel-spectrogram images in 3 formats: AAA (amplitude x3), APX (amplitude, phase, amplitude*phase), APD (amplitude, phase, delta of amplitude; default, stored as 1 s units, `preprocess_mels_160_1sAPD.py` suggests 160 mels, UNVERIFIED as no number in text). Background subtraction (AAA only, stationary part zeroed): "Not sure". Data domain transfer (noisy only): map each noisy clip's "average power spectrum" to the curated regime: "Not sure", later "doubt of bug found".
- **Model / backbone:** "specgram" hand-crafted small AlexNet-like model; DenseNet121; fast.ai.
- **Head / pooling:** not stated.
- **Label handling:** "Soft relabeling with Co-occurrence probability" (Worked; acts like regularisation, "Training curve behaves like when mixup is applied"). Dataset sets: TRN_CURATED, TRN_NOISY, TRN_NOISY_SINGLE (100 per class, one random label), TRN_NOISY_BEST50S (50 single samples per class, some oversampled); fixed train/valid columns, two curated valid sets.
- **Loss:** not stated.
- **Augmentation:** Mixup (`MIXUP_ALPHA`, "essential to avoid overfitting"); "MixMatch like Mixup" mixing curated with noisy samples (`MIXMATCH_ALPHA`), incomplete MixMatch.
- **Training schedule:** pretrain on full TRN_NOISY ("smaller subset ... resulted in less-performance, confirmed at least with 3 attempts"), then train on TRN_CURATED + TRN_NOISY_SINGLE from pretrained weights.
- **Pseudo-labelling / distillation / semi-supervised:** none beyond soft relabelling.
- **Inference:** TTA 10 (`tta_mode=2`); arithmetic mean, and per-class per-model weighting by each model's per-class lwlrap ("found to be effective"). In comments: arithmetic mean beat geometric mean for him; test-clip rolling mean "helps pushing accuracy for about 0.05 or more".
- **Reported effect of each technique (CV/LB):** no numeric gains given beyond the comment above.
- **What did not work:** background subtraction and domain transfer marked "Not sure"; he later "stopped trimming silence head / tail part of clips ... it seems to be better not".

#### Rank 78, Audio4Fun (discussion/95890, title "96th Place"; title rank vs API rank 78 UNVERIFIED which is final)
- **Front end:** clip duration 1/2/3 s tried, 2 s best; mel channels 128/180/192, 180 chosen; per-clip random frame picks max 5 (vs 10).
- **Model / backbone:** VGG16 with modified last layers; CRNN with GRU tried (competitive on curated only, not tuned); 1D RNN on raw audio "performed badly".
- **Head / pooling:** single FC 512 beat 2 FC 2048; BN-Dropout placed before the weight layer (per arXiv 1905.05928); dropout 0.7.
- **Label handling:** noisy reduction by clustering 7 Essentia temporal and spectral features, then "Validate the selected noisy dataset by curated-only model" with confidence = r * label_weight_per_class / lwlrap_per_class, best r=5. Unbalanced data kept. 5-fold.
- **Loss:** not stated.
- **Augmentation:** SpecAugment without time warping; mixup.
- **Training schedule:** batch 64/128/256 "didn't show much difference"; all on Kaggle kernels.
- **Pseudo-labelling / distillation / semi-supervised:** none beyond selection.
- **Inference:** "average of the predicetions from all frames"; "no improvement with any TTA".
- **Reported effect of each technique (CV/LB):** (public LB) curated + validated noisy "around 0.02 score boost"; 2 s vs 1 s +0.01, vs 3 s +0.02-3; 180 mels +0.02; max 5 vs 10 frames +0.01; BN-Dropout order +0.03; dropout 0.2 to 0.5 +0.031, 0.5 to 0.7 +0.001; 10-fold vs 5-fold +0.004.
- **What did not work:** under+oversampling to class average ("produced a worse result"); 2 FC 2048; 1D raw RNN. Admitted bug: feature-extraction window "too short", possibly making the clustering step "more like random pick of noisy data".

#### Rank 107, 03:00 AM (discussion/95383, title "155th place"; title vs API rank UNVERIFIED which is final)
- **Front end / model / loss / training:** not stated (vanilla PyTorch, KFold, mean of fold predictions).
- **Reported effect:** none numeric.
- **What did not work:** "Octave convolution doesn't seem to work well on spectrograms"; simple mean stacking of folds noted as a missed opportunity. Lessons: team early, input transformations matter more than architecture tunnel vision.

#### Rank 210, Robert Bracco (discussion/95202, title "627th Place Solution"; title vs API rank 210 UNVERIFIED which is final)
- **Front end:** log-mel on 2 s windows (random crop of long clips, pad short); later 1 s overlapping windows, 224x224 images; tried delta/acceleration channels and varying n_fft as extra channels ("didn't seem to help at all"); progressive resizing 64 to 128 to 224 ("didn't do much").
- **Model / backbone:** resnet18 in fastai, trained from scratch; LR "slice(1e-1, 1e-2)" (reversed discriminative LR converged faster).
- **Head / pooling:** not stated.
- **Label handling:** model-based cleaning: keep 1 s windows whose prediction matched the label (first without grouping by source clip, admitted leakage; later out-of-fold via k-fold, curated only).
- **Loss:** not stated.
- **Augmentation:** own SpecAugment implementation.
- **Training schedule:** joined with 8 days left; k-fold with OsciiArt's stratified multilabel split.
- **Pseudo-labelling / distillation / semi-supervised:** second-stage model reading an 80xN "image" of stacked per-window predictions to predict clip labels.
- **Inference:** overlapping-window averaging over the whole clip.
- **Reported effect of each technique (CV/LB):** local lwlrap 0.74-0.76 vs ~0.51 submitted; cleaned-data model .90 local (daisukelab suspects leakage); holdout accuracy: mean 67%, geometric mean 61%, stacked-image second stage 71%; LB: second stage 0.531, plain mean 0.54.
- **What did not work:** geometric mean (worse than arithmetic here); second-stage prediction-image model (no LB gain); extra channels; progressive resizing.

### Repos and papers
Fonseca et al., "Audio tagging with noisy labels and minimal supervision", DCASE2019 Workshop, arXiv 1906.02975. Repos in the table; DCASE 2019 tech reports for Akiyama (4th), Bouteillon (8th), Liu/Kuaiyu (11th), Zhang/3x6min (20th); Ebbers workshop paper (5th). LSEP arXiv 1704.03135; SpecAugment (topic 90464); MixMatch (topic 91827); Lsoft is the README's reference [3] (not resolved here, UNVERIFIED citation).

---

## Bank summary

| Competition | Writeups found | Ranks 1 to 3 covered | Notes |
|---|---|---|---|
| whale-detection-challenge | 7 | 1, 2 (3 missing) | file-order leak used by both winners |
| ICML 2013 Right Whale Redux | 6 | 1, 2, 3 | Hefele's leak post (0.9973 without audio) restarted the contest |
| mlsp-2013-birds | 7 | 1, 2, 3 | location prior alone ~0.84 to 0.86 |
| NIPS4B 2013 | 9 | 1, 2, 3 | clip-duration and filename banned mid-contest |
| Text Normalization EN | 5 | 1 only (2, 3 missing) | stage-1 test = public GitHub data, two-stage restart |
| Text Normalization RU | 6 | 1, 2, 3 | 1st = OpenNMT seq2seq, 3rd = rules |
| TF Speech | 14 | 1, 2, 3 | no leak documented; "good bug" and Eureka! removal are the stories |
| Freesound 2018 | 8 | 1, 2, 3 | top 3 via DCASE reports; Judges' Award Emilia_NTU |
| Freesound 2019 | 20 | 1, 2, 3 | stage-2 re-run bug swapped 1st and 2nd |

UNVERIFIED items in this file: 44 (search "UNVERIFIED"). Technique blocks: 86, one per writeup (whale 13, birds 16 incl. ELM@KE and ABIA split, text norm 14 incl. Aarsen, rank 13 and rank 14 comment-level extras, TF Speech 15 incl. S4 rank-6 comment, Freesound 2018 8, Freesound 2019 20).
