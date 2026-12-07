# Kaggle Audio & Speech: Writeup Bank, Part 3d (BirdCLEF+ 2026)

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

## BirdCLEF+ 2026: Brazilian Pantanal (`birdclef-2026`)

### Facts

| Field | Value |
| --- | --- |
| Start | 2026-03-11 (Timeline page; API dateEnabled 2026-03-11T17:05Z) |
| Entry + team merger deadline | 2026-05-27, 23:59 UTC (Timeline page) |
| Final submission deadline | 2026-06-03, 23:59 UTC (Timeline page; API deadline 2026-06-03T23:59Z) |
| Teams / competitors / submissions | 4,094 teams, 5,026 competitors, 152,756 submissions (API). The overview paper repeats exactly these three numbers. The Kaggle recap topic 705051 (2026-06-08) gives slightly different counts after cleanup: "14,233 registrations and 5,013 participants on 4,084 teams", 151,771 submissions, 109 countries, 1,285 first-time competitors (16 in the top 100). |
| Prize split | USD 50,000 total, 5 prizes: 1st $15,000, 2nd $10,000, 3rd $8,000, 4th $7,000, 5th $5,000 (Prizes page). Separate optional best working note award: two awards of $2,500 each (Prizes page; topic 702627). |
| Host | Cornell Lab of Ornithology (API). Overview paper: prize money sponsored by Google; competition supported by the Bezos Earth Fund AI for Climate and Nature Grand Challenge. |
| Metric | "a version of macro-averaged ROC-AUC that skips classes that have no true positive labels" (Evaluation page; API evaluationAlgorithm "Birdclef ROC AUC"). One row per 5-second window, one probability column per class (234). Classes with no positive label in the scored split are dropped from the macro average. The Evaluation page states nothing about ties or padding rows; not stated. |
| Classes | 234 class columns (data page): birds, amphibians, mammals, reptiles, insects. Codes are eBird codes for birds and iNaturalist taxon IDs for non-birds; most insects are "sonotypes" (e.g. `47158son16`) rather than species (data page). Overview Table 1: Aves 162, Amphibia 35, Insecta 28, Mammalia 8, Reptilia 1. 206 classes have focal training clips; 28 (25 insects, 3 amphibians) have none. |
| Train data | `train_audio/`: Xeno-canto and iNaturalist recordings, resampled to 32 kHz, ogg (data page). Overview: 35,549 focal clips (Aves 34,799; Amphibia 451; Insecta 199; Mammalia 99; Reptilia 1). New this year: some `train_soundscapes` "labeled by expert annotators" in `train_soundscapes_labels.csv` (5-second segments, semicolon-separated labels) (data page). Overview: 1,305 soundscape files processed, 657 annotated and 648 left unannotated; annotated train files hold 1,478 labelled 5-second intervals covering 75 species. Several writeups cite "66 labeled soundscape files" (27th place) and "708 labeled `train_soundscapes` rows" (110th place). Some test species occur only in labelled train soundscapes, not in train_audio (data page). |
| Test | About 600 one-minute soundscapes, 32 kHz ogg, hidden; filenames encode site, date and hour (data page). Overview: 7,200 scored 5-second segments from 35 recorders (23 SwiftOne, 12 SM4) at 18 locations in Mato Grosso do Sul, labelled by 12 Brazilian experts. |
| Unlabelled data | Unlabelled `train_soundscapes` from roughly the same locations; dates and times do not overlap the test set (data page). |
| Inference limit | CPU notebook at most 90 minutes; GPU submissions disabled ("only have 1 minute of runtime"); internet disabled; freely and publicly available external data and pretrained models allowed (Code Requirements page; API maxCpuRuntimeMinutes 90, maxGpuRuntimeMinutes 0). Overview paper adds: 2 CPU cores, 16 GB RAM, 30 GB disk, and that one unoptimised Perch 2.0 pass over the test set took "approximately 30 to 45 minutes". Note: the 4th place writeup describes a "4 vCPU" budget; the two sources disagree. |
| Team size / daily subs | 5 / 5 per day (API) |
| Public / private split | API leaderboardPercentage 34 (public 34%, private 66%). Overview paper says private 65% / public 35%. |

### Final private leaderboard, top 10

| Rank | Team | Private | Public rank (score) | Writeup |
| --- | --- | --- | --- | --- |
| 1 | Nikita Babych | 0.96574 | 1 (0.96720) | yes, topic 704752 |
| 2 | tennogh | 0.96013 | 12 (0.95995) | yes, topic 704399 |
| 3 | kapenon | 0.95992 | 541 (0.95087) | yes, topic 704420 |
| 4 | BirdCLEF+ 2026 Team (yiheng, shtljw, tonylica) | 0.95902 | 3 (0.96334) | yes, topic 704309 |
| 5 | Jiacheng Ma | 0.95824 | 26 (0.95715) | yes, topic 704602 |
| 6 | Sinan Calisir | 0.95762 | 9 (0.96061) | yes, topic 704949 |
| 7 | 空飛ぶ宝石 (takanashihumbert) | 0.95715 | 45 (0.95541) | yes, topic 704292 |
| 8 | kazumax | 0.95675 | 73 (0.95396) | yes, topic 704770 |
| 9 | Yannan Chen | 0.95661 | 2 (0.96703) | yes, topic 704887 |
| 10 | coolz | 0.95627 | 11 (0.95995) | yes, topic 704271 |

All values from the API leaderboard. Shake-ups (computed from public rank):
- Biggest riser: kapenon, public 541 to private 3 (up 538 places; +0.00905 from public to private score). kazumax rose 73 to 8, the 7th place team 45 to 7, Jiacheng Ma 26 to 5, tennogh 12 to 2.
- Only 4 of the public top 10 stayed in the private top 10 (public 1, 2, 3, 9). Fell out: public 4 "more exp is all you need" to 28, public 5 "ggkush - anilclaw" to 21, public 6 YK to 15, public 7 BUET_Perceptron to 17, public 8 Arunodhayan to 19, public 10 Youssef Ouertani to 42.
- Public 2 (Yannan Chen, 0.96703) fell to private 9 (0.95661), a drop of 0.01042, the largest public-to-private score drop in the top 10. The winner held rank 1 on both boards.

### All published writeups (44 Kaggle writeups found)

Rank is the API private rank; several authors title their post with a different rank (likely pre-cleanup; the recap topic says some teams were disqualified after the deadline). Writeup URLs below are the `writeup_url` from the facts index (prefix `https://www.kaggle.com/competitions/birdclef-2026/`), else the discussion URL.

| Private rank | Team | Title / URL | One-line key idea |
| --- | --- | --- | --- |
| 1 | Nikita Babych | 1st Place Solution: Noisy Student Meets Distillation, `writeups/1st-place-solution-noisy-student-meets-distillati` | Cosine distillation of CNN backbones from Perch v2, then 2-iteration Noisy Student with capped-label LSS and PL injectors; diverse heads (SED, MLP, genus, Amphibia/Insecta specialist) rank-blended 0.8/0.2 with native Perch v2. |
| 2 | tennogh | 2nd Place: Diverse Ensemble with Pseudo-Labeling and a Taxon Specialist, `writeups/2nd-place-diverse-ensemble-with-pseudo-labeling-a` | Five rounds of soundscape pseudo-labelling on XC-pretrained EfficientNetV2-S / NFNet without Perch KD (to keep diversity), soft AUC + 0.25 BCE, Insecta specialist, plus public Perch and Distilled SED members, near-equal weights. |
| 3 | kapenon | 3rd Place Solution, `writeups/3rd-place-solution` | Three-model OpenVINO ensemble (2025-2nd fine-tune with and without PL, Perch-KD seresnext26t), careful sampling shares, site/hour prior fusion and per-file refinement. |
| 4 | BirdCLEF+ 2026 Team | 4th Place Solution: BirdCLEF+ 2026, `writeups/4-th-place-solution` | Perch v2 (weight 0.40) as rank-gating prototype over two SED and two Perch-distilled SED models; CPU lane scheduler, OpenVINO + ONNX. |
| 5 | Jiacheng Ma | 5th Place Solution: Diversity and Bug, Both Are All You Need, `writeups/5th-place-solution-both-are-all-you-need` | Perch-distilled CNN SEDs (hgnetv2b0, effv2s 5s/10s, effb3) blended 0.6/0.4 with ProtoSSM + Distilled SED; a multiplicative dB-domain filter augmentation "bug" gave 0.01+. |
| 6 | Sinan Calisir | 6th Place Solution, `writeups/6th-place-solution` | Independent soft pseudo-label tracks per backbone (ECA-NFNet, SwinV2, EffNetV2), single shared-mel OpenVINO graph, equal rank blend with public Perch/ProtoSSM/Distilled SED. |
| 7 | 空飛ぶ宝石 | BirdCLEF 2026 7th solution, `writeups/2026-birdclef-7th-solution` | Hand re-labelling of ~4k multi-label clips into 10 s windows, taxonomy-name fixes, 10 s SED with Perch v2 / BirdSet distillation, own ProtoSSM + MLP. |
| 8 | kazumax | 8th Place Solution, `writeups/8th-place-solution` | 5 s Perch-distilled SEDs plus a second stage of GRU/LSTM and LightGBM/XGBoost stackers using 60 s context, site/hour priors, sonotype-specific branches. |
| 9 | Yannan Chen | Private 9th / Public 2nd solution: Fight against randomness, `writeups/private-9th-public-2nd-solution` | XC-pretrained EffNetV2-S at 10 s / 2 segments with a class-interaction module trained only on unmixed labelled soundscapes, external data, Noisy Student. |
| 10 | coolz | 10th solution, simple model as always, `writeups/10th-solution-simple-model-as-always` | Trainable PyTorch port of Perch v2 with a 4-layer SED transformer head, 20 s input, ONNX/OpenVINO, ecological priors (site/hour, day/night, amphibian month). |
| 11 | Oh Captain! My Captain! | 11th Place Solution (and the 3rd Place that Got Away) [Without Perch], `writeups/704258` | No Perch: small EfficientNets on 480-mel, hop 1001, 20 s inputs, CE with a "nocall" class; an unselected stage-1 ensemble scored 0.959 private. |
| 12 | Bobbing Redstart | 12th place solution: MixMax Consistency Regularization, `writeups/12th-place-solution-mixmax-regularization` | No Perch distillation; recovered 369 corrupted files, dedup, MixMax mixup consistency regularization (author's CEUR note won a best working note award). |
| 13 | riesentots | 13th place solution, `writeups/13th-solution` | 6 OpenVINO CNN/SED models blended 0.5/0.5 with a public Perch/ProtoSSM notebook; own ensemble was 0.953 private alone. |
| 14 | Dieter | 14th place solo gold solution, `writeups/14th-place-solo-gold-solution` | 20 s EffNetV2-B3 SED student, BirdNET-v3-style neck diversity branch, ProtoSSM/Perch branch, histogram-matched per-taxon-group blend. |
| 16 | goonew | 16th Place Solution, `writeups/16th-place-solution` | Public Perch/ProtoSSM branch + SED pretrained on 2021 to 2025 BirdCLEF data, soft AUC loss, hard-negative weighting, background-bed augmentation. |
| 17 | BUET_Perceptron | Not Just Birds: Cross-Mutation Distillation meets Selective State Spaces, `writeups/not-just-birds-cross-mutation-distillation-meets` | Cross-family pseudo-labels (each backbone family taught by another) after self-PL collapsed, plus a Mamba SSM over Perch embeddings, rank fusion. |
| 18 | Win or lose? | 18th Place Solution: Ensemble is all we need, `writeups/birdclef-2026-18th-place-solution-ensemble-is-all` | 3-model rank ensemble with TTA (0.957 private) of SEDs, Perch-distilled models and a Perch/ProtoSSM branch. |
| 19 | Arunodhayan | Solution Writeup (19th place), `writeups/birdclef-2026-solution-writeup-19th-place-sel` | EfficientNetV2-S pretrained on 9,257 XC + iNat species (birds + non-birds) to 0.946 single, HGUNet-SED, ProtoSSM branch, genus smoothing. |
| 21 | ggkush - anilclaw | Private 21st / Public 6th Place Solution, `writeups/22nd-place-solution` | Perch v2 ported to PyTorch and fine-tuned end-to-end as an SED, rank-blended 0.45/0.55 with the strongest public pipeline. |
| 23 | Natsume | Private 24th solution, `writeups/private-24th-solution` | MSE backbone distillation from Perch v2 on 2025 + 2026 audio, supervised training, pseudo-labelling ensemble. |
| 25 | Tucker Arrants | 25th Place, `writeups/26th-place-solution` | Author of the public "Distilled SED" notebook; MSE Perch distillation plus pseudo-MixUp Noisy Student. |
| 26 | The Mythos of Sisyphus | 27th place solution, `writeups/27th-place-solution` | Started from a 0.733 public kernel; SED backbones + ProtoSSM + texture specialist, per-taxon temperatures; Claude Code vs Codex notes. |
| 27 | RB, AK, S | 27th Place Solution: Listening to the Pantanal, `writeups/listen-to-the-pantanal` | OpenVINO SEDs with Perch embedding and soft-label distillation + Perch/ProtoSSM branch, per-class rank fusion; best working note award (CEUR Vol-4283 paper323). |
| 32 | Nakamatsu Bird Lab | 33th place solution with manual data cleaning, `writeups/33th-place-solution-including-manually-data-cleani` | Public 1001 to private 33 by keeping own Noisy Student CNNs (weight 0.40 + 0.10) next to a public ProtoSSM (0.50). |
| 57 | Alexander Gremyakov | 57th place writeup, `writeups/57th-place-writeup` | Guarded ensemble on public Perch/ProtoSSM core with BirdNET+ V3 preview converted to ONNX as auxiliary. |
| 60 | Musa Peker | A Multi-Branch Ensemble Solution (60th), `writeups/birdclef-2026-a-multi-branch-ensemble-solution-6` | Perch + ProtoSSM anchor plus SED, EfficientNet, pseudo-label models and a small diversifier branch. |
| 74 | yukiZ | LB 30th/PB 74th Sol. / Insecta coin-toss CV, `writeups/lb-33thpb-80th-sol` | Three-approach ensemble incl. distillation from Perch v2 and BirdNET+ V3.0 preview; reports Insecta CV near chance. |
| 96 | Auto-Claude-Code-Rui | 96th Place Solution: Only Claude Code + custom harness, `writeups/96th-place-solution-only-claude-code-custom-har` | Fully automated run with a custom Claude Code harness (claude-opus-4-6 / 4-7). |
| removed | tom99763 | 101 place Pure Claude-Code Solution (Got Removed from Competition), `writeups/101-place-pure-claude-code-solution` (discussion 704391) | Autonomous Claude Code research loop with Gmail-approval gate for each submission; team not on final LB. |
| 110 | Taimo | 118th Place Silver Medal Solution, `writeups/birdclef-2026-118th-place-silver-medal-solut` | Per-class rank-percentile blend: Perch/ProtoSSM 0.75, eca_nfnet_l1 0.15, dm_nfnet_f0 0.10; deselected a better private sub. |
| 115 | DTeam | ProtoSSM + SED Blend & Why Rank-Space Taxonomy Smoothing is a Trap, `writeups/protossm-sed-blend-and-why-rank-space-taxonomy-smo` | ProtoSSM V2 + public SED ONNX; warns against taxonomy smoothing in rank space (CEUR paper334). |
| 127 | Mehmet Özer | 126th Place Solution: EfficientNet-B0 SED + Perch Distillation, `writeups/135th-place-solution-efficientnet-b0-sed-perch` | B0 SED with Perch distillation and 8 PL rounds, inside a public ProtoSSM + MLP probe notebook. |
| 129 | Kirderf | 128th Place Solution Writeup, `writeups/birdclef-2026-136th-place-solution-writeup` | General overview of a Perch + SED ensemble (opening only read). |
| 138 | payanotty | 137th: ProtoSSM + 3 SED models ensemble, `writeups/137th-solution-protossm-3-sed-models-ensemblep` | ProtoSSM + effnet-b0 / convnext-tiny / mobilenet-large SEDs; public 0.955 to private 0.944. |
| 150 | Blue Bird of Happiness | 149th Place Solution, `writeups/149th-place-solution-private-0-94352` | Perch anchor + custom SED ensemble + light taxonomy smoothing + selective SED tail rescue. |
| 168 | junicus | EoS9 + V68 NFNet Add-on, `writeups/eos9-v68-nfnet-add-on-ai-assisted-birdclef-202` | Public EoS9 ensemble + one ONNX NFNet SED branch, file-level TopN scaling. |
| 177 | pl | Robust Multispecies Audio Classification, `writeups/robust-multispecies-audio-classification-for-birdc` | Report-style overview of a multi-model pipeline (opening only read). |
| 272 | chandrasen pandey | Bronze: EoS, OOF Gating and PCEN Sidecars, `writeups/birdclef-2026-bronze-eos-oof-gating-and-pcen-si` | CPU-safe EoS ensemble with OOF-gated PCEN sidecar models. |
| 273 | Jeki Wan Taufik | Anchor-Based Ensemble with Controlled Sidecar Corrections, `writeups/anchor-based-ensemble-with-controlled-sidecar-corr` | One rank-optimised anchor (96.95% weight) with constrained sidecar corrections. |
| 1324 | mayakaripel | Efficient Bird Species Detection Using Distilled SED Ensembles, `writeups/efficient-bird-species-detection-using-distilled-s` | Five-fold distilled SED, clip/frame fusion, EMA temporal smoothing (written in working-note format). |
| 1504 | Mikhail Karchevskiy | A TabPFN-Inspired ICL / Retrieval-Based Pipeline, `writeups/birdclef-2026-a-tabpfn-inspired-icl-retrieval` | In-context learning over Perch embeddings with support/query examples and label attention. |
| 1945 | Z & Teacher G | 1935th Place Solution, `writeups/birdclef-2026-1935th-place-solution` | Local validation system and runtime-safe Perch-feature ensemble, ~0.922 public. |
| 289 (self-reported, UNVERIFIED) | not stated | What we learned by NOT beating 0.950: a negative-results map, discussion 704405 | Measured negative results around the public 0.950 plateau (~890 teams tied there). |
| not stated | not stated | [0.92+] Solution Approach for BirdCLEF+ 2026, discussion 707874 | 6-member ONNX ensemble, private 0.92041, packaged as an identification app. |

External team sources found: GitHub repos for 2nd (https://github.com/FlorentinGe/Birdclef2026-2ndplace), 5th (https://github.com/jak-ma/BirdCLEF2026-5th-solution), 9th (https://github.com/yannan90/birdclef-2026-private-9th-public-2nd-solution), 10th (https://github.com/610265158/birdclef26), 11th (https://github.com/sahmedcodes/birdclef26-weekend-11thplace-3rd), 127th (https://github.com/ozermehmett/birdclef-2026-126th). CEUR-WS team working notes are listed in the organizer section below.

### Decision logs, ranks 1 to 3

#### 1st: Nikita Babych (solo)
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/1st-place-solution-noisy-student-meets-distillati

Summary: The 2025 winner returned and found "None of last year's ideas were producing competitive results". He adopted Claude Code for software work ("DS agent [...] me; software agent [...] Claude Code") and kept modelling decisions himself. Every model is a timm CNN on 5-second, 32 kHz mels (128x384 or 160x512, n_fft 2048, power 1), first distilled from Perch v2 embeddings with a cosine loss through a linear projection (11 epochs, LR 5e-4), then fine-tuned at LR 2e-4. Labelled soundscapes (LSS) enter via an "injector" that mixes LSS chunks into focal samples with the label sum normalised to 0.5. Self-training (Multi-Iterative Noisy Student from 2025) only worked after capping pseudo-label sums (0.75) and running LSS and PL injectors on disjoint focal samples. The final ensemble has 9 fine-tuned models (regnety_032, eca_nfnet_l0, tf_efficientnetv2_s, tf_efficientnet_b3 specialist; SED, MLP and genus heads; one distilled from AudioProtoPNet-5-BirdSet-XCL) rank-blended 0.8 with native Perch v2 at 0.2. Validation: two LSS splits (Site-22 held-in, greedy species-coverage split), averaged.

| # | Observation | Hypothesis | Experiment | Evidence | Decision | Quote |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2-iteration self-training ensemble without Perch scored LB 0.931, below agent-written public notebooks using only Perch | Perch knowledge is needed | Two-phase training: distil backbone to Perch v2 embeddings, then fine-tune | LB 0.935+ without any self-training | Distil every model first | "So I accepted the rules of the club and started experimenting with Perch distillation" |
| 2 | Choice of distillation loss | not stated | Cosine vs unnormalised MSE | Cosine "converged faster and better" (no number) | Cosine loss | "I settled on **cosine** because it converged faster and better than unnormalized MSE" |
| 3 | LSS injector overfitted quickly even at a few injections per batch | Full-weight labels on very few LSS samples dominate training | Normalise sampled LSS label sum to 0.5 | "After that it started working pretty well" (no number) | Label sum 0.5, injection ratio 0.25 to 0.75, 2 clean LSS chunks per batch | "normalizing the sampled LSS label sum to 0.5 instead of assigining 1 to each label" |
| 4 | Any PL on pre-distilled models made results "much worse" than no PL | Distillation + LSS give a strong base; noisy PL "pull the entire signal toward themselves" | Cap PL label sum (0.75) below focal; LSS (ratio 0.1875) and PL (ratio 0.75) injectors on separate focal samples | 2-seed eca_nfnet_l0 SED: supervised 0.935, PL iter 1 0.946, iter 2 0.950, iter 3 0.949 (LB) | Mostly 2 iterations (one model 3, one model 1) | "the two injectors **must not overlap**" |
| 5 | Models longer than 5 s did not work well this year | LSS-based domain adaptation benefits from removing context outside the labelled chunk | 5 s vs longer inputs | not stated numerically | 5-second chunks | "Stripping context beyond the labeled 5-second chunk tells the model where to focus" |
| 6 | Rare amphibians indistinguishable in crowded soundscapes | Genus signal is shared across congeners | Genus-level target model, prediction spread back to all species in the genus | "~0.001-0.002" when stuck at LB 0.96+ | Keep genus SED model | "sometimes it was enough to get the main genus signal" |
| 7 | Plenty of Site 22 samples | Non-LSS species are rare at Site 22 | Mask non-LSS species for Site 22 | "~0.002" | Keep | "Surprisingly, that worked." |
| 8 | Perch native predictions scored ~0.9 on LSS-overlap species yet helped the blend | Perch carries the non-LSS species with no test-domain labels | Blend tests on LB | Most of the Perch boost came from non-LSS species (no number) | Rank-transform each class, blend 0.8 fine-tuned / 0.2 Perch | "its native predictions were essential to the ensemble" |
| 9 | Distillation + self-training produce highly correlated models | Diversity must come from design | Re-distil backbone per model, vary heads, label spaces, inputs, teachers | Two seeds of otherwise identical distilled models gave "a noticable boost" | 9-model diverse ensemble + Perch | "I **re-distilled backbone each time**" |
| 10 | Extra XC / iNat data for target species | not stated | Add external data | "consistently worse" | Competition data only (except the Amphibia/Insecta specialist: 41,127 samples, 1,903 species) | "made results consistently worse" |
| 11 | Validation vs LB tuning | Domain-tailored LSS splits give a stable signal | Tune training and post-processing on Site-22 + greedy splits | Validation-tuned params beat params readjusted for the LB (no number) | Post-processing tuned per pipeline on validation | "even better than when I tried to readjust them specifically for the LB" |

Links: inference notebook https://www.kaggle.com/code/nikitababich/birdclef2026-1st-place-inference ; models https://www.kaggle.com/datasets/nikitababich/birdclef-2026-1st-place-models ; source https://www.kaggle.com/datasets/nikitababich/birdclef-2026-1st-place-src-inference ; Perch 2.0 paper https://doi.org/10.48550/arXiv.2508.04665 ; AudioProtoPNet https://huggingface.co/DBD-research-group/AudioProtoPNet-5-BirdSet-XCL ; 2025 1st place writeup https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n ; extra-data dataset https://www.kaggle.com/datasets/nikitababich/birdclef2025-1st-place-extra-data .

#### 2nd: tennogh (solo)
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/2nd-place-diverse-ensemble-with-pseudo-labeling-a

Summary: A self-described "relative beginner" using Claude CLI for code. TL;DR: "Public Perch+Improved distilled SED+Own CNN pipeline+Insecta specialist". Own CNNs (EfficientNetV2-S, EfficientNet-B0/B4, NFNet; XC-pretrained backbones from the 2025 2nd place) were trained through one focal pseudo-label round and five soundscape pseudo-label rounds, using 5 s windows, average pooling (GeM hurt), mel 128 / hop 512 / n_fft 2048 / fmin 20 / fmax 16000, waveform mixup plus freq/time masking, and finally soft AUC + 0.25 BCE. Perch distillation was deliberately dropped to keep ensemble diversity. Final: 7 members (public Perch, modified Distilled SED, 1st/3rd/4th/5th-round CNNs, Insecta b0 specialist at 50% of the Insecta ensemble), roughly equal weights, ~87 min inference; 0.959 LB / 0.960 PB.

| # | Observation | Hypothesis | Experiment | Evidence | Decision | Quote |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Strong public Perch notebooks already existed; even early 0.8+ CNNs ensembled well with them | Value lies in ensembling potential | Build own pipeline while preserving decorrelation | not stated numerically | Main goal: diverse own models | "my main goal was to develop my pipeline while preserving ensembling potential" |
| 2 | Perch KD gave about +0.02 across backbones but raised inter-model correlation | Correlation would cost ensemble gains | Compare with and without KD | Best LB: comp data only 0.881; with Perch KD 0.896 | Drop Perch KD entirely | "So I decided to not use it at all to preserve ensembling potential (unclear if that was a good idea or not)" |
| 3 | All validation strategies unreliable; LSS AUC correlation with LB ~0.2 | not stated | Several holdout designs and LB proxies | ~0.2 correlation | Use LB as main signal | "ultimately they were all unreliable and I used LB as the main signal" |
| 4 | GeM pooling planned from 2025 solutions | not stated | A/B GeM vs average pooling | GeM "hurt my scores everytime" | Average pooling | "GeM actually hurt my scores everytime I A/B tested it" |
| 5 | Round 2 stalled | Mixing soundscapes into focal data is wrong | Substitute soundscape chunks for labelled data (p 0.5, later 0.6); 5 s only | Round 2 best NFNet 0.922 LB | Substitution, 5 s windows | "I stopped mixing the soundscapes into the labeled data and started substituting them instead" |
| 6 | Needed a stronger start | Domain pretraining helps | XC-pretrained backbones from 2025 2nd place with their mel specs (round 3) | Round 3 best EffNetV2-S 0.934 LB / 0.933 PB | Keep XC-pretrained backbones and their mels | "Thanks to those, my models started breaking 0.930 LB" |
| 7 | Wanted diversity via loss | Soft AUC decorrelates from BCE | Soft AUC alone, then soft AUC + 0.25 BCE (round 4) | Round 4 best EffNetV2-S 0.938 LB / 0.935 PB | Soft AUC + 0.25 BCE | "my best models were with a combination of AUC loss and a small component of BCE loss (I settled with 0.25)" |
| 8 | Insecta specialist (2025 1st place recipe, extra XC data) | Taxon specialist covers insects | Add for Insecta only, with upweighting | +0.002 LB; +0.004 with 5x upweight; no help for Amphibia; PL training of it made LB worse | Insecta specialist at 50% of Insecta ensemble | "adding it for insecta only raised LB by 0.002, and by 0.004 with 5x upweighting" |
| 9 | Overweighting certain models degraded PB | Equal weights are robust to LB noise | Compare weighting schemes | Final 0.959 LB / 0.960 PB (API 0.95995 public, 0.96013 private) | Near-equal weights, slight down-weight of correlated r3 to r5 models | "I credit the equal-weighted ensemble and the relative lack of LB overfitting strategies with my final result" |
| 10 | Post-processing | not stated | Public "sonotype mirroring" and "temporal continuity"; smoothing variants | Small consistent boost; smoothing failed or neutral | Keep the two public steps | "most notably any form of smoothing" |

Links: inference notebook https://www.kaggle.com/code/tennogh/2nd-place-0-960-submission ; GitHub https://github.com/FlorentinGe/Birdclef2026-2ndplace ; public notebooks used: https://www.kaggle.com/code/hideyukizushi/bird26-reproduce-perch-protossm-resssm-inf-train , https://www.kaggle.com/code/mtoshidesu/test-0-948 , https://www.kaggle.com/code/tuckerarrants/bc2026-distilled-sed ; 2025 2nd place pretrained backbones https://www.kaggle.com/datasets/vladimirsydor/bird-clef-2025-pretrained-models .

#### 3rd: kapenon (solo)
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/3rd-place-solution

Summary: Three-model OpenVINO (IR) ensemble: 2025-2nd fine-tune `tf_efficientnetv2_s_in21k` + attention SED head without PL (weight 0.4, 5 folds, TTA), the same with PL (0.2, folds 1 and 3), and a Perch-KD `seresnext26t_32x4d` (DistillHead + SEDHead, mel 256, with PL, 0.4, 5 folds) based on tuckerarrants' Distilled SED baseline. Pseudo labels in a single round, unlabelled windows sampled with `1/sqrt(site_count)`. Post-processing: site / hour / site-by-hour prior fusion in logit space (weight 0.2, shrinkage `w = N/(N+K)`), file confidence scale (top-2 mean, power 0.4), rank-aware scaling (per-file max, power 0.4), adaptive delta smoothing. Climbed from public 541 to private 3.

| # | Observation | Hypothesis | Experiment | Evidence | Decision | Quote |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | "ensembling gave a large boost" | Members should differ in features, backbone and recipe | Vary mel (256 z-score vs 128 z-score+min-max), backbone (seresnext26t vs efficientnetv2_s), recipe | Perch KD + 2025-2nd FT (w/o PL) pair "raised the score the most" (no number) | 3-member diverse ensemble | "I varied the following points to make the members as different as possible" |
| 2 | The two 2025-2nd FT models share mel and architecture | Redundant members add little | Weighting | not stated numerically | w/ PL version weight 0.2 | "so I kept the w/ PL weight low at 0.2" |
| 3 | Macro AUC, extreme imbalance, domain gap, soundscape-only species, site bias | "all come down to sampling" | Tune rare-species upsampling, focal / labelled / unlabelled batch shares (0.95/0.05 or 0.7/0.1/0.2), site weighting `1/sqrt(site_count)` | not stated numerically | Sampling as the main lever | "**I paid special attention to the sampling strategy.**" |
| 4 | Pseudo labels | not stated | One PL round from a 3-model ensemble (incl. eca_nfnet_l0 Perch KD) | not stated | "Generated in a single round only (no iterative loop)" | same |
| 5 | Own ideas vs public | Public knowledge was stronger | Adopted public post-processing and past top-solution recipes | Public 0.95087 (rank 541) to private 0.95992 (rank 3), +0.00905 (API) | Final mix of shared ideas | "My own ideas could not beat methods based on publicly shared information" |

Links: inference kernel https://www.kaggle.com/code/kapenon/birdclef2026-3rd-place-submission ; 2025 2nd place recipe https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab ; Distilled SED Baseline discussion https://www.kaggle.com/competitions/birdclef-2026/discussion/694479 .

### Ranks 4 to 10 scorecards

| Rank / team | Backbone(s) | Front end | Head / pooling | Augmentation | Pseudo-labelling | Distillation | Export | Ensemble vs time | What did not work |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 BirdCLEF+ 2026 Team | Perch v2 (frozen); EfficientNetV2-S-IN21K x3 (2025 2nd XC pretrain); SeriesResNext26d-32x4d (2021 to 2024 BirdCLEF pretrain) | v2s: 128 mels, hop 256, 40 to 14000 Hz, mel power 2.5, 10 s; others 128 or 256 mels, hop 512, 5 s | SED; distill models add Linear to 1536-d Perch space, GeM frequency pooling, temporal attention | Audio mix p 0.5 or half-mix, Freq/Time mask, STFT random filtering on one model, balanced sampler, soundscapes 5x | Perch-distill models: PL from a 0.938 SED + 0.934 PerchDistill at 0.5 threshold (0.934 to 0.942 LB) | Perch v2 embedding distillation | v2s_2025_2nd via OpenVINO; Perch via ONNX Runtime | 5 models, weights Perch 0.40, SED blend 0.26, PDENS 0.34; "rank-gating composite" with Perch as ranking prototype; CPU lane scheduler 2 vCPU per lane | Own XC pretraining on 814K recordings / ~7,489 species; standard SED-ensemble PL; AnuraSet data; external data over 100 per species |
| 5 Jiacheng Ma | hgnetv2b0, efficientnetv2s (5 s and 10 s, 2025 pretrained), efficientnetb3 | 128x313 (5 s), 128x626 (10 s), 384x384 (b3) | SED head replaced by another design (from ttahara HGNetV2 baseline); clipwise only at inference | Max-lambda mixup, filter aug (multiplicative in dB: the "bug", +0.01+), wave noise/gain/shift, time-mask SpecAugment | 1 iteration on two models; self-distillation 2 iterations on effv2s | All CNNs Perch-distilled ("Distillation(50%)" of single-model gains) | not stated | `0.6*(CNNs) + 0.4*(0.6*ProtoSSM + 0.4*Distilled SED)`; TTA dual window (+2.5 s shift); different post-processing per position | Same post-processing applied to all models "actually hurts LB" |
| 6 Sinan Calisir | ECA-NFNet, EfficientNetV2 (2025 XC pretrain), SwinV2 | 32 kHz, 128 mels, n_fft 2048, hop 512, fmin 20, 5 s; SwinV2 resized 256x256 | not stated beyond 2025 2nd place codebase | Mixup p 0.5 waveform, SpecAugment p 0.3, RandomFiltering min_db -20; class-balanced sqrt sampler; focal BCE; label smoothing 0.05; SWA top-3 | 3 rounds (NFNet, SwinV2), 2 (EffNetV2), independent tracks, soft labels: keep segment if any p at least 0.55, zero below 0.05 | none in own models | Each ensemble exported as a single OpenVINO graph with log-mel computed once (saved 7 to 8 min) | Own ensembles ~40 to 45 min (0.950 to 0.951 public / 0.954 private), equal rank blend with public Perch/ProtoSSM/Distilled SED; TTA dropped for more models | 10/20 s inputs; post-processing beyond temporal smoothing; other backbones (resnest50d, convnext, seresnext26d, regnety_040, rexnet_150); hard labels; Perch with own PL recipe |
| 7 空飛ぶ宝石 | tf_efficientnetv2_s (Perch v2 teacher), mambaout_tiny (BirdSet teacher), eca_nfnet_l0 (BirdSet teacher), ~0.946 to 0.949 each | n_fft 1024 or 2048, 128 mels, hop 320, fmin 50, fmax 16000, 10 s input resized to 128x512 | timm backbone + SED head | Nocturnal-with-nocturnal mixup p 0.8; rare classes upsampled to 20 to 30 | 1 round, ~10k PL samples weight-sampled per epoch | Perch v2 and AudioProtoPNet-5-BirdSet-XCL, switched on from epoch 6 or 8, backbone not detached; model soup of epochs [24, 28, 32] | not stated | Rank ensemble of 4 SED + own ProtoSSM + MLP (+0.005); 90 min "more than enough" | mambaout_kobe (faster, about -0.003); public ProtoSSM extras (site-hour prior, residual model, heavy post-processing) dropped for overfitting risk. Data work: hand re-labelled ~4k multi-label clips, fixed 3 taxonomy name mismatches and Perch `1595929` mapping |
| 8 kazumax | efficientnet_v2_b3, regnety_016, maxxvitv2_nano_rw_256, 3 folds | 5 s, 32 kHz, 192x320 dB-mel | SED attention head with frequency GeM; clipwise loss only (segmentwise weight 0.0); loss = soft CE + 0.03 negative-logit penalty | Shift, gain, FilterAugment, SpecAugment, max_mixup_waveform, sumix_waveform | SED PL: keep row if max p at least 0.40, soft targets at least 0.10; multiple rounds did not help | Online Perch v2 1536-d embedding distillation, cosine, weight 10.0 | SED backbones OpenVINO IR; heads and stackers PyTorch | Second stage: GRU/LSTM (residual for non-sonotype, direct for sonotype) + LightGBM/XGBoost residual stackers with site/hour priors and neighbour logits. Stepwise private: baseline 0.92496, + Perch distill 0.94070, + PL 0.94875, + stackers 0.95675 | Fine-tuning on previous BirdCLEF data; multiple PL rounds; Perch label targets in distillation |
| 9 Yannan Chen | EfficientNetV2-S (2025 XC pretrain); eca_nfnet for diversity (self-pretrained hgnetv2_b4, regnety032, seresnext26t failed) | sr 32000, 128 mels, n_fft 2048, win 2048, hop 512, fmin 20, fmax 16000; 10 s with 2 sub-segments | GeMFreq + attention head, clip + frame-max BCE; class-interaction residual MLP trained only on unmixed labelled soundscapes | Waveform mixup p 0.5, Beta(0.4), labelled soundscapes kept clean; min_sample 100; EMA 0.999 | Noisy Student ~2 rounds, power 1.3 to 1.4; ~+0.01 public, private roughly flat around 0.95 | none ("I missed some good ideas this time (Perch distillation especially")) | not stated | Submissions: 4 to 6 groups, 0.967/0.956 and 0.966/0.956 (public/private). Post-deadline: two raw models scored 0.962 / 0.958 | Site/hour prior blend turned net-negative late; multi-mel, fmin sweeps, finer hop; 15 s and 20 s windows |
| 10 coolz | Perch v2 CNN backbone, trainable PyTorch port | Perch built-in frontend, 128 mels, stride 320, sr 32000, 20 s input | Linear 1536 to 512 + RoPE, 4-layer SED transformer (8 heads), dual att/max head over 4 context windows | Gain plus or minus 4 dB p 0.8, time/freq masking p 0.5, mixup p 1.0; sample weights 80 to 500 files per label, soundscapes x2.5 | Unclear benefit; "10~12 pseudo-labeled samples" appended | none stated | ONNX via OpenVINO, 5 folds | Single model family ("Actually single model is good enough"); post-processing: site/hour/site-by-hour prior fusion, day/night correction, Amphibia month prior, file confidence scale, per-taxon temporal smoothing | Non-Perch backbones (HGNet, BirdSet XC pretraining) reached only ~0.94 |

Note on rank 8: the writeup header states "Public LB: `0.94751`", while the API public score for kazumax is 0.95396 (public rank 73); the stepwise table in the writeup also uses 0.94751. The discrepancy is unexplained.

### Organizer recap, CLEF working notes, and external sources

Host topics:
- Topic 702627, "BirdCLEF+ Working Notes [...] Winners announcement" (stefankahl, posted 2026-05-25, edited later). Announces the two best working note awards ($2,500 each): "Listening to the Pantanal: Runtime-Constrained Distillation and Diversity-Aware Ensembling for BirdCLEF+ 2026" (Rashmi Banthia, Stefano Morelli, Aman Kapoor; private 27) and "Mixup Consistency Regularization for Noise-Robust Bioacoustic Classification for BirdCLEF 2026" (Antoine Masquelier; private 12). Edit 06/18: "We received 21 working notes". Timeline: working notes due June 17, notification June 24, camera-ready July 6, 2026; 4 to 8 pages, CEUR-WS template, EasyChair LifeCLEF Lab Task 2. The hosts asked specifically for descriptions of "AI-assisted workflows" and provided a suggested AI tool usage statement. CLEF 2026: Friedrich-Schiller-Universität Jena, September 21 to 24, 2026.
- Topic 705051, "Recap of Competition [...] Congratulations to the Winners!" (Kaggle team, 2026-06-08): 14,233 registrations, 5,013 participants, 4,084 teams, 151,771 submissions, 109 countries; "We've cleaned the leaderboard and disqualified some teams that have violated the rules."
- Topic 704391, "101 place Pure Claude-Code Solution (Got Removed from Competition)" (tom99763, 2026-06-04): describes a fully automated Claude Code "permanent self-driving research loop" (orchestrator agent, daemon scripts, state and ledger files) in which every submission waits for an emailed human approval via Gmail MCP; author reports 1 to 2 hours of personal work per week. The title says the team was removed; the body does not state the reason (reason UNVERIFIED). The team does not appear in the facts-file leaderboard extract.
- Topic 681146, "[placeholder] Claude-Code Results for BirdClef2026" (tom99763, 2026-03-13): a running log of Claude Code progress, e.g. 0.849 LB on 2026-03-15, 0.918 on 03-19, "53 rounds and 1099 tested methods" by 03-22, 0.938 by 04-04. The 1st, 2nd and 25th place writeups cite this author's experiments as an influence.

CLEF 2026 overview paper (published; checked on CEUR-WS):
- Volume: CEUR-WS Vol-4283, "CLEF 2026 Working Notes" (Jena, 21 to 24 September 2026), https://ceur-ws.org/Vol-4283/ . The overview PDF states "published 2026-10-04".
- Title: "Overview of BirdCLEF+ 2026: Acoustic Species Identification in the Pantanal, South America", pp. 4315 to 4331, https://ceur-ws.org/Vol-4283/paper317.pdf . Authors: Stefan Kahl, Tom Denton, Larissa Sayuri Moreira Sugai, Liliana Piatti, Wener Hugo Arruda Moreno, Mariana Motti Barbosa, Maximilian Eibl, Carolline Zatta Fieker, Carolina Martins Garcia, Daiene Louveira Hokama Sousa, João Emílio de Almeida Júnior, Ryan Christopher Kridler, Mario Lasseck, Alyson Vieira de Melo, Henning Müller, Matheus de Oliveira Neves, Matheus Gonçalves dos Reis, Lucas Korzune Sampaio Teles, Karl-L. Schuchmann, José Luiz Massao Moreira Sugai, Kirk Thiago Pedroso Azevedo, Priscila do Nascimento Lopes, Marinez Isaac Marques, Holger Klinck, Hervé Glotin, Hervé Goëau, Willem-Pier Vellinga, Robert Planqué, Alexis Joly. (PDF downloaded and read in full text.)
- What it says: 28 target classes with no focal data (25 insects, 3 amphibians); models trained purely on focal recordings averaged ROC-AUC 0.521 on them, teams using soundscape segments, pseudo-labelling or external data reached 0.842. Top-five class means: Aves 0.972, Amphibia 0.924, Mammalia 0.915, Reptilia 0.887, Insecta 0.785, with "a substantial advantage for the first-place team in Insecta" attributed to its insect specialist. Top 20 separated by about 0.010 ("ranging from 0.96588 for the first-place team to 0.95554 for the twentieth-place team"); ranks 2 to 20 by 0.0046. Winning methods listed: Perch 2.0 embedding distillation (1st place), ensembles, iterative pseudo-labelling, soft AUC + BCE, taxon-specific (insect) backbones, rank-gating, genus smoothing and circadian / seasonal priors; across the top 20, eco-temporal priors improved macro ROC-AUC "by an average of 0.024 (from 0.938 to 0.962)". It notes the adoption of AI coding agents such as Claude Code and repeats the 1st place view that agents excel at code but not at ML novelty. It states "The following 22 working notes were submitted and reviewed".
- Discrepancies between the overview and the API leaderboard (drafters should cite the API): overview 1st 0.96588 vs API 0.96574; overview rank-2 value 0.96014 vs API 0.96013; overview says Chen secured "10th place overall with a private leaderboard score of 0.95759" vs API rank 9, 0.95661; overview says Lu & Tsai reached "a private leaderboard score of 0.94824" for the 13th place system vs API rank 13 private 0.95550; public/private split 35/65 vs API 34/66.
- Umbrella paper cited by the overview: Picek et al., "Overview of LifeCLEF 2026: AI challenges for biodiversity understanding and ecosystem management", CLEF 2026, Springer (LNCS; not fetched; URL UNVERIFIED).

Team working notes on CEUR-WS Vol-4283 (titles and authors from the volume index; PDFs other than the overview not opened, so content is taken from the overview's summaries):
- Top 10: Yannan Chen (private 9), "Class Interaction as Domain Recalibration: A Variance-Aware Sound-Event-Detection Pipeline for BirdCLEF+ 2026", https://ceur-ws.org/Vol-4283/paper330.pdf . No other top-10 team has a note in the volume index.
- Masquelier (private 12), "Mixup Consistency Regularization for Noise-Robust Bioacoustic Classification for BirdCLEF 2026", https://ceur-ws.org/Vol-4283/paper350.pdf (best working note award).
- Lu & Tsai (13th place system per the overview), "What Moves, and What Misleads, the BirdCLEF+ 2026 Leaderboard", https://ceur-ws.org/Vol-4283/paper349.pdf .
- Farazi & Reza (BUET_Perceptron, private 17), "Cross-Mutated Semi-Supervised Learning and Selective State-Space Fusion for BirdCLEF+ 2026 Soundscape Recognition", https://ceur-ws.org/Vol-4283/paper340.pdf .
- Cheng, Zhao, Ran, Yuan, Wang ("place 18th overall" per the overview), "Rank Before Fusion: A Calibration-Robust Three-Branch Bioacoustic Ensemble for BirdCLEF+ 2026", https://ceur-ws.org/Vol-4283/paper331.pdf .
- Banthia, Morelli, Kapoor (private 27), "Listening to the Pantanal", https://ceur-ws.org/Vol-4283/paper323.pdf (best working note award; linked from the 27th place writeup).
- Deng & Deng (DTeam, private 115), "Perch-Distilled ProtoSSM with Rigorous Post-Processing", https://ceur-ws.org/Vol-4283/paper334.pdf .
- Others: Altundal paper321; Anwanane paper322; Benjwal "TaxaMoE" paper324; Colling paper333; Dukle paper335; Liu paper348; Menta "Optimising the Measurable Layer: An Autonomous Agentic Workflow" (Claude Code, "14 silent runtime timeout failures") paper352; Miyaguchi, Gustineli, Cheung "Can Tokens Compete?" paper353; Ren paper359; Shanmugam paper363 (181st per overview); Shi "Auditing Perch V2" (31 of 234 classes missing from Perch's eBird head) paper364; Tanasel "Public-Kernel Monoculture" paper369; Weill paper370; plus Whyme Labs and Etheredge (GREBE) cited in the overview, paper numbers not seen (UNVERIFIED).

### Per-writeup technique blocks, private ranks 1 to 30 (23 writeups)

Ranks are API private ranks. Numbers are quoted as written by each team; "not stated" means the writeup does not say. Teams in ranks 1 to 30 with no writeup in the facts index: 15 (YK), 20, 22, 24, 28 ("more exp is all you need"), 29, 30.

#### 1. Nikita Babych (0.96574)
- Front end: 32 kHz, 5 s clips, n_fft 2048, f_min 0, f_max 16000, power 1; 128x384 (hop about 417) for eca/regnety/b3, 160x512 (hop about 313) for EffNetV2-S; abs-max normalised slices. Perch v2 member uses its native frontend.
- Model / pretrain: `regnety_032.ra_in1k`, `eca_nfnet_l0.ra2_in1k`, `tf_efficientnetv2_s.in21k_ft_in1k`, `tf_efficientnet_b3.ns_jft_in1k`; backbones distilled from Perch v2 (one from AudioProtoPNet-5-BirdSet-XCL); plus Perch v2 native with linear head over "203 overlpping targets".
- Head / pooling: SED attention head on most; one MLP head; one genus-level SED head; b3 specialist with extended Amphibia + Insecta label space.
- Labels: LSS injected by mixup with element-wise max labels, label sum normalised to 0.5; PL label sum cap 0.75; genus model trained on per-genus max labels and scattered back to species; non-LSS species masked at Site 22; restricted heads scattered to 234 with a mask.
- Loss: distillation phase cosine to teacher embeddings; fine-tune CE on normalised species/genus labels.
- Augmentations: mixup p 0.5; LSS injector ratio 0.25 to 0.75 (0.1875 during self-training), 2 clean LSS chunks per batch; PL injector ratio 0.75.
- Schedule: distil 11 epochs, LR 5e-4, one-cycle cosine, AdamW, batch 64; fine-tune 8 to 15 epochs (40 for the Amphibia/Insecta specialist), LR 2e-4, same optimiser/scheduler/batch. Validation: Site-22 split + greedy split, averaged.
- PL / distillation: Multi-Iterative Noisy Student from 2025, 1 to 3 iterations per model (mostly 2); power transform and max-label-sum sampling kept from 2025; backbone re-distilled for every model.
- Inference: 9 fine-tuned models + Perch v2; fine-tuned post-processing: LSS site prior (lambda 0.5, logit space), per-file max boost (alpha 0.20), class-conditional temporal kernel ([0.33, 0.33, 0.33] Amphibia/Insecta, [0.2, 0.6, 0.2] others), genus (0.15) and class (0.05) taxonomy smoothing, delta TTA shifting pooling by 2 frames (SED only); Perch: 5-chunk (0.7) and 12-chunk (0.05) window-max blend plus taxonomy smoothing; per-class rank transform, blend 0.8 fine-tuned / 0.2 Perch. Export format and measured runtime not stated.
- Reported effects: no Perch, 2-iteration self-training ensemble LB 0.931; distillation without self-training LB 0.935+; PL iterations on a 2-seed eca_nfnet_l0 SED: 0.935, 0.946, 0.950, 0.949; genus model "~0.001-0.002"; Site 22 masking "~0.002" (see decision log).
- Did not work: extra XC/iNat data for target species ("consistently worse"); inputs longer than 5 s; plain PL on pre-distilled models ("much worse"); MSE distillation (slower, worse than cosine).

#### 2. tennogh (0.96013)
- Front end: XC-pretrained models use 128 mels, hop 512, n_fft 2048, fmin 20, fmax 16000; 5 s windows for most, one 20 s focal / 5 s soundscape model, Insecta model 20 s. Lower hop then resize found better than reaching size via hop.
- Model / pretrain: EfficientNetV2-S, EfficientNet-B0 (Insecta), NFNet; 2025 2nd place XC-pretrained backbones; 2025 1st place NFNet checkpoint early on; public Perch embedding model and modified public Distilled SED as members.
- Head / pooling: SED head with average pooling (GeM rejected).
- Labels: focal pseudo-label round for secondary labels; soundscape chunks substituted (not mixed) at p 0.5 then 0.6; sonotype mirroring post-processing.
- Loss: BCE early; final soft AUC + 0.25 BCE.
- Augmentations: waveform mixup, frequency and time masking.
- Schedule: cosine warm restarts in round 1; SWA on some checkpoints; epochs, LR, batch not stated.
- PL / distillation: 1 focal PL round + 5 soundscape PL rounds; pseudo powers 1.55, 1.0, 1.2, 1.2, 1.2 (BCE models), 1.0 (AUC+BCE); Perch gated into round 1 labels; Perch KD tried and dropped.
- Inference: 7 members (Perch 23 min, Distilled SED v2_s 25 min, r1 NFNet 17 min, r3 v2_s 6 min, r4 v2_s 6 min, r5 NFNet 9 min, Insecta b0 8 min solo times), "around 87min" total; near-equal weights, slightly lower for r3 to r5; post-processing: public "sonotype mirroring" and "temporal continuity", Gaussian smoothing kept in SED pipeline. Export format not stated.
- Reported effects: best single LB/PB by stage 0.881/0.869, Perch KD 0.896/0.891, focal PL 0.917/0.91, r1 0.919/0.926, r2 0.922/0.929, r3 0.934/0.933, r4 0.938/0.935, r5 0.933/0.932; Insecta specialist +0.002, +0.004 with 5x upweight; final 0.959 LB / 0.960 PB.
- Did not work: GeM; 20 s framework; ViT (never past 0.9); background noise augmentation; other augmentations; smoothing post-processing; PL for the Insecta model; overweighting individual models; PaSST did not fit the 90 min budget; ConvNeXt too slow.

#### 3. kapenon (0.95992)
- Front end: 32 kHz, 5 s windows; 2025-2nd FT mel 128 (z-score + min-max); Perch KD mel 256 (z-score only); n_fft/hop not stated.
- Model / pretrain: `tf_efficientnetv2_s_in21k` from the 2025 2nd place checkpoint; `seresnext26t_32x4d` Perch KD (from tuckerarrants' Distilled SED baseline); PL source also used Perch KD `eca_nfnet_l0`.
- Head / pooling: AttHead (SED); Perch KD has DistillHead + SEDHead.
- Labels: hard primary + secondary labels for focal; hard labels for labelled soundscape windows; soft sigmoid PL for unlabelled windows; 234 classes.
- Loss: BCE + Focal (label smoothing 0.005 w/o PL, 0.05 w/ PL); Perch KD: classification + distillation loss.
- Augmentations: wave mixup, SpecAugment (1 freq mask width at most 10, 2 time masks width at most 10), RandomFiltering (n_bands 4, gains -20 to 0 dB), rare-species upsampling; Perch KD adds gain, noise, time shift, focal mixup.
- Schedule: 5 folds each; FT w/o PL AdamW lr 5e-4, CosineAnnealingWarmRestarts, 20 epochs, batch 128; FT w/ PL lr 1e-3, 20 epochs, batch 64; Perch KD lr 5e-4, 2-epoch warmup + cosine, 25 epochs, batch 64. Batch shares 0.95/0.05 (no PL) or 0.7/0.1/0.2 focal/labelled/unlabelled.
- PL / distillation: single round; unlabelled windows sampled with `1/sqrt(site_count)`; Perch v2 KD.
- Inference: OpenVINO IR; weights 0.4 / 0.2 / 0.4; TTA `0.4 x standard + 0.3 x adjacent shifted windows` on FT w/o PL only; prior fusion (site, hour, site x hour; K 8/8/4; `logit(pred) + 0.2 x logit(prior)`), file_confidence_scale (top-2 mean, power 0.4), rank_aware_scaling (per-file max, power 0.4), adaptive_delta_smooth (`alpha = 0.20 x (1 - max_prob)`). Runtime not stated.
- Reported effects: no per-technique numbers; public 0.95087 (rank 541) to private 0.95992.
- Did not work: "My own ideas could not beat methods based on publicly shared information" (specific failures not stated).

#### 4. BirdCLEF+ 2026 Team (0.95902)
- Front end: v2s: 128 mels, hop 256, 40/14000 Hz, mel power 2.5, 10 s; v2s_2025_2nd: 128 mels, hop 512, 20/None, power 2.0, 5 s; distill models: 256 mels, hop 512, 20/16000, power 2.0, 5 s.
- Model / pretrain: Perch v2 (no fine-tuning); EfficientNetV2-S-IN21K x3 (2025 2nd place XC pretrain); SeriesResNext26d-32x4d (2021 to 2024 data pretrain). Baseline from Starry's 2025 code (tf_efficientnetv2_b3 pretrained on 2021 to 2024 data, ~0.897).
- Head / pooling: SED; distill models add Linear to 1536-d Perch space, learnable GeM frequency pooling, temporal attention.
- Labels: soundscapes 5x upsampled; external iNat/XC capped at 100 per species; balanced sampler; sonotype mirroring in post-processing.
- Loss: Weighted BCE (v2s), FocalBCE alpha 0.25 gamma 2.0 (v2s_2025_2nd), BCE (distill models).
- Augmentations: audio-level mix p 0.5 or half-mix p 0.5; FreqMask + TimeMask (not v2s); STFT random filtering (v2s_2025_2nd only).
- Schedule: batch 256/64/64/64; epochs 40/50/30/30; LR 5e-5/1e-4/5e-4/5e-4; AdamW; CosineAnnealing / CosineWarmRestarts / Warmup+Cosine.
- PL / distillation: distill models trained on PL from a 0.938 SED and 0.934 PerchDistill at threshold 0.5; Perch v2 embedding distillation.
- Inference: v2s_2025_2nd on OpenVINO, Perch on ONNX Runtime; 4 vCPU scheduler with 2 lanes of 2 vCPU; weights Perch 0.40, SED blend 0.26 (0.70/0.30), PDENS 0.34 (0.25/0.75); "Rank-gating composite" blend; post-processing: genus smoothing alpha 0.12, time-of-day prior alpha 1.0, sonotype mirroring, fat-tail temporal smoothing radius 3, weights proportional to distance^-1.5. Total runtime not stated (~20 min per single model).
- Reported effects: v2s: baseline 0.897; remove spectrum aug / mel mixup / upsample LSS 0.910; last year's v2s pretrain 0.928; time prior "generated by claude code" 0.935; hop 256 / 128 mels / power 2.5 0.938. Distill: baseline 0.914; v2s pretrain 0.934; PL 0.942; seresnext26d 0.942.
- Did not work: own XC pretraining (814K recordings, ~7,489 species); SED-ensemble soft PL ("Only Perch-based pseudo labels ... led to meaningful gains"); AnuraSet; external data threshold above 100 per species.

#### 5. Jiacheng Ma (0.95824)
- Front end: lms shapes 128x313 (5 s), 128x626 (10 s), 384x384 (b3, 5 s); sample rate and n_fft not stated; mel parameters "minimized ... as much as possible" for speed.
- Model / pretrain: hgnetv2b0, efficientnetv2s (2025 Sydorskyy pretrained), efficientnetb3; all Perch-distilled; built from ttahara's HGNetV2-B0 baseline.
- Head / pooling: original SED head "replaced by another design"; inference uses clipwise only.
- Labels: competition focal + soundscapes concatenated; upsampling on hgnet only.
- Loss: BCE.
- Augmentations: audio mixup with lambda = max(beta, 1 minus beta), Beta(alpha, alpha); filter aug as `features * 10**(freq_filt/10)` with db_range (-6, 6), 3 to 6 bands (the "bug"); gain jitter, noise, shift; time-mask SpecAugment.
- Schedule: fold 0 only, two seeds per model; epochs/LR not stated.
- PL / distillation: effv2s 2-iter self-distillation + 1 PL iteration; effb3 1 PL iteration; Perch distillation on all.
- Inference: `Final = 0.6*(0.25*hgnet + 0.40*effv2_5s + 0.25*effv2_10s + 0.10*effb3) + 0.4*(0.6*proto + 0.4*sed)` with public ProtoSSM and Distilled SED; TTA dual window (normal + 2.5 s shift); smoothing [0.1, 0.8, 0.1]; file peak scale (top-k mean); different post-processing at different positions. Export and runtime not stated.
- Reported effects: best single model: baseline 0.88 to 0.895; + data aug 0.895 to 0.905; + Perch distillation 0.905 to 0.915; + pretrained 0.915 to 0.925; + self-distilled 0.925 to 0.928; + PL iter 1 0.928 to 0.935; TTA +0.005 to 0.008; post-processing +0.005 to 0.01; dB-multiplication filter aug "0.01+"; gain split "Distillation(50%), various data augmentations(30%), model architecture(20%)".
- Did not work: CV/LB correlation search; same post-processing on all models "actually hurts LB".

#### 6. Sinan Calisir (0.95762)
- Front end: sr 32000, n_mels 128, n_fft 2048, hop 512, f_min 20, normalized, fixed amplitude_to_db; 5 s windows; SwinV2 resized to 256x256.
- Model / pretrain: ECA-NFNet, EfficientNetV2 (from `tf_efficientnetv2_s_in21k_pretrain_from_bigXCV2Ext_swa.ckpt`), SwinV2; 2025 2nd place codebase.
- Head / pooling: not stated beyond the 2025 2nd place code.
- Labels: soft PL; class-balanced sampler with sqrt class weights; label smoothing 0.05.
- Loss: BCE focal.
- Augmentations: waveform mixup p 0.5, SpecAugment p 0.3, RandomFiltering min_db -20.
- Schedule: RAdam lr 1e-3 fp32 (NFNet, EffNetV2); AdamW lr 5e-4, wd 0.05, bf16 (SwinV2); cosine to 1e-6; batch 64 (SwinV2 32); 30 to 50 epochs, final 10; SWA top-3 by val AUC; soundscape-only validation stratified by site.
- PL / distillation: 3 rounds NFNet and SwinV2, 2 rounds EffNetV2, independent tracks, final labels ensembled; keep segment if any species p at least 0.55, zero below 0.05; EfficientNet teacher temporally smoothed and power 1.5; no distillation in own models.
- Inference: each ensemble a single OpenVINO graph (waveform (batch, 160000) in, log-mel once, weighted average out), saved 7 to 8 min; ECA-NFNet + EffNetV2 5 folds each, ECA-NFNet + SwinV2 2 folds each, each ~40 to 45 min; equal rank blend with public Perch/ProtoSSM-Distilled SED; temporal smoothing; no TTA.
- Reported effects: without PL 0.900 to 0.915; with final labels 5-fold ECA-NFNet and SwinV2 0.945 to 0.950 alone; own ensembles 0.950 to 0.951 public / 0.954 private; final 0.95762 private.
- Did not work: 10/20 s inputs; top-k and file-level scaling; resnest50d, convnext, seresnext26d, regnety_040, rexnet_150; hard labels; own PL recipe on Perch; own Perch pipeline (2 to 3 weeks).

#### 7. 空飛ぶ宝石 (0.95715)
- Front end: n_fft 1024 or 2048, n_mels 128, hop 320, fmin 50, fmax 16000; 10 s input, 1000 frames downsampled to (128, 512).
- Model / pretrain: `tf_efficientnetv2_s` (Perch v2 teacher), `mambaout_tiny` (BirdSet teacher), `eca_nfnet_l0` (BirdSet teacher); own ProtoSSM + MLP.
- Head / pooling: timm backbone + SED head.
- Labels: ~4k multi-label clips hand re-labelled into 10 s windows; 3 taxonomy synonym fixes; Perch mapping `1595929` Lysapsus limellum to Pseudis limellum; rare classes upsampled to 20 to 30.
- Loss: not stated (classification + distillation).
- Augmentations: nocturnal-with-nocturnal mixup p 0.8.
- Schedule: about 30 epochs, LR 1e-3; distillation enabled from epoch 6 or 8; random 5 s cut of each 10 s sample fed to the teacher; model soup of epochs [24, 28, 32].
- PL / distillation: one PL round, ~10k PL samples weight-sampled per epoch; Perch v2 or AudioProtoPNet-5-BirdSet-XCL distillation, backbone not detached; ProtoSSM trained on "the 66 labeled soundscapes + my own pseudo labels".
- Inference: rank ensemble of 4 SED + 1 ProtoSSM-style model; 90 min "more than enough"; export and post-processing not stated.
- Reported effects: mel tuning moved single model from "can hardly break 0.92" to 0.94 (no PL); singles 0.946 to 0.949; own ProtoSSM model about +0.005; mambaout_kobe about -0.003 vs tiny.
- Did not work: public ProtoSSM site-hour prior, residual model and post-processing dropped for overfitting risk.

#### 8. kazumax (0.95675)
- Front end: 32 kHz, 5 s (160000 samples), 192x320 dB-mel; soundscapes cut into 12 non-overlapping 5 s clips.
- Model / pretrain: `efficientnet_v2_b3`, `regnety_016`, `maxxvitv2_nano_rw_256`, 3 folds; starting point the public Distilled SED discussion 694479.
- Head / pooling: frequency GeM + SED attention head; segmentwise loss weight 0.0.
- Labels: secondary labels used; PL rows kept if max p at least 0.40, soft targets at least 0.10; stacker PL top 5 classes only; sonotype groups set to group max.
- Loss: soft CE + 0.03 negative-logit penalty (logits above -5.0 on zero targets, top 5% removed).
- Augmentations: random shift and gain, FilterAugment, SpecAugment, `max_mixup_waveform`, `sumix_waveform`.
- Schedule: not stated (epochs, LR, optimiser).
- PL / distillation: one PL round for SED; online Perch v2 embedding distillation, cosine, weight 10.0.
- Inference: OpenVINO IR backbones, PyTorch heads and stackers; stackers (non-sonotype: GRU 0.5, LSTM 1.0, LightGBM 0.5, XGBoost 1.0, residual; sonotype: GRU 0.5, LSTM 0.5, direct) with site/hour/site-hour priors; smoothing [0.1, 0.2, 0.4, 0.2, 0.1]; runtime not stated.
- Reported effects (public / private): baseline 0.90870 / 0.92496; + Perch distillation 0.91565 / 0.94070; + PL 0.93608 / 0.94875; + stackers 0.94751 / 0.95675.
- Did not work: fine-tuning on previous BirdCLEF data; multiple PL rounds; Perch label targets in distillation.

#### 9. Yannan Chen (0.95661)
- Front end: sr 32000, n_mels 128, n_fft 2048, win 2048, hop 512, fmin 20, fmax 16000; 10 s windows with 2 sub-segments.
- Model / pretrain: 2025 XC-pretrained EfficientNetV2-S; eca_nfnet for diversity.
- Head / pooling: GeMFreq + attention head (clip + frame logits) + zero-init class-interaction MLP (2 x n_cls to 128 to n_cls) on unmixed labelled soundscape rows only.
- Labels: multi-hot mix labels; `min_sample = 100` per rare class; external XC/iNat capped at 200 per species.
- Loss: BCE on clip logits and frame-max logits.
- Augmentations: waveform mixup MixProb 0.5, MixAlpha 0.4 (Beta(0.4, 0.4)), n_max 2, labelled soundscapes never mixed on the left.
- Schedule: AdamW lr 5e-4, wd 1e-4, batch 64; 30 epochs = 2 warmup + 20 flat + 8 cosine; EMA 0.999 from epoch 3; 4 folds (focal StratifiedKFold, soundscapes GroupKFold).
- PL / distillation: Noisy Student, soft labels power 1.3 to 1.4 as mixup targets, ~2 rounds (tables show rounds 1 to 5); no Perch distillation.
- Inference: ensembles of 4 to 6 model groups; taxon-aware smoothing (texture alpha ~0.35 neighbour mean, event alpha ~0.15 neighbour local max); file-post `probs * file_top`. Export and runtime not stated.
- Reported effects (public / private): exp_A 0.939/0.944; + class interaction 0.939/0.947; 10 s 0.946/0.948; 10 s + CI 0.952/0.950; + external data 0.958/0.955; Noisy Student from exp_D 0.962/0.953 (round 3), 0.963/0.951 (round 5); from exp_E 0.962/0.954, 0.962/0.950; submissions 0.967/0.956 and 0.966/0.956; post-deadline raw two-model ensemble 0.962/0.958.
- Did not work: self-pretrained hgnetv2_b4, regnety032, seresnext26t; multi-mel, fmin sweeps, finer hop; 15 s and 20 s; site/hour prior blend (turned negative above ~0.95).

#### 10. coolz (0.95627)
- Front end: Perch v2 built-in frontend, 128 mel bins (frozen), stride 320, sr 32000; 20 s training input; 60 s file into 6000 frames at inference.
- Model / pretrain: Perch v2 CNN backbone ported to PyTorch (`perch_v2_pytorch.pth`, conversion "with the help of gpt"), emb_dim 1536.
- Head / pooling: Linear 1536 to 512 + RoPE, 4 SED transformer layers (8 heads, MLP ratio 4, RMSNorm, proj_drop 0.1), dual head (attention logits, max logits) over num_context 4.
- Labels: sample weights: labels with more than 500 files low weight, fewer than 80 high weight; strong soundscape data x2.5.
- Loss: BCE.
- Augmentations: gain plus or minus 4 dB p 0.8; time/frequency masking p 0.5; mixup p 1.0.
- Schedule: cosine with warmup 0 to 2.5e-4 to 1e-6, about 10 epochs; 5 folds.
- PL / distillation: "10~12 pseudo-labeled samples" appended; benefit unclear; no distillation.
- Inference: ONNX via OpenVINO, 5 folds; prior fusion (site, hour, site x hour), smooth day/night correction, sigmoid, Amphibia month prior, file confidence scale, per-taxon temporal smoothing; runtime not stated.
- Reported effects: no-PL base model 0.951 public "a month earlier"; other per-step numbers not stated.
- Did not work: non-Perch backbones (HGNet, BirdSet XC pretraining) "only reached approximately 0.94"; Mamba/sequence substitutes kept similar scores, no diversity gain.

#### 11. Oh Captain! My Captain! (0.95599), the "3rd place that got away"
- Front end: 480 mels, hop 1001, n_fft 4096; 20 s audio giving "exactly 20 frame probabilities" (one per second); sample rate not stated.
- Model / pretrain: EfficientNet family: B0_NS, V2B0, V1B1, B1NS, LITE1, LITE2, B2; no Perch.
- Head / pooling: SED (architecture diagram only); framewise outputs.
- Labels: extra "nocall" class.
- Loss: CrossEntropyLoss in training, sigmoid at inference.
- Augmentations: not stated.
- Schedule: stage 0 and 1 train audio only; stage 2 + train soundscapes; stage 3 + XC additional data; epochs/LR not stated.
- PL / distillation: not stated.
- Inference: selected ensemble STAGE0_B0 + STAGE1_B0 + STAGE0_B1 + STAGE2_B0 + STAGE2_B2 + STAGE3_B0; export and runtime not stated.
- Reported effects (public / private): stage 0 ensemble 0.936/0.944; stage 1 (B0_NS + V2B0 + V1B1) 0.943/0.959, "would have achieved 3rd place"; stage 2 0.948/0.958; selected final 0.953/0.955.
- Did not work: mels above 480 "didn't help"; Perch fine-tuning infeasible on the author's GPU.

#### 12. Bobbing Redstart (0.95581)
- Front end: not stated (spectrogram inside the model module).
- Model / pretrain: tf_efficientnetv2 b0, b3, s with own Xeno-Canto pretraining; 2-layer classification head.
- Head / pooling: 2-layer head; pooling not stated.
- Labels: 369 corrupted files recovered from source URLs; 86 hash duplicates removed (`hash_tensor`); manual removal of non-calling windows (e.g. Bos taurus); iteratively mined silent soundscapes as negatives; 71 and 92 extra XC recordings via synonyms; insect sonotype loss down-weighted on focal clips.
- Loss: class-wise asymmetric loss (CASL): gamma+ 0.5/0/0/0.5/0 and gamma- 0.5/0.5/2/0.1/0.5 for Aves/Amphibia/Insecta/Mammalia/Reptilia; plus MixMax consistency regularisation (max of labels in the mix, consistency between individual and mixed predictions across augmentations).
- Augmentations: augmentation regimes light/strong/extreme; mixup alpha 0.2 to 2 per model.
- Schedule: AdamW, cosine 5e-4 to 1e-6, batch 32; epochs not stated.
- PL / distillation: online pseudo-labelling from per-fold baseline teachers, predictions sharpened and averaged; no Perch distillation.
- Inference: 8 models; logit sharpening T 0.8, 2.5 s sliding-window TTA (max of own and neighbours), smoothing for Amphibia and Insecta, file-level max smoothing, model-derived priors (site, hour, month); export and runtime not stated (compiled models shared).
- Reported effects (local AUC / public / private): BCE 0.889/0.917/0.917; CASL + XC pretrain + consistency 0.918/0.938/0.940; XC pretraining "around 0.01" on both LBs; post-processing chain: raw 0.9476/0.9413, + sharpening 0.9477/0.9418, + sliding window 0.9555/0.9517, + smoothing 0.9588/0.9560, + priors 0.9595/0.9558; ensemble 0.960/0.956.
- Did not work: early Perch experiments "weren't promising"; priors slightly negative on private (-0.0002).

#### 13. riesentots (0.95550)
- Front end: CNNs n_fft 2048, hop 313, win 626, n_mels 256, fmin 20, fmax 16000, power 2.0; SEDs n_fft 2048, hop 512, win 2048, n_mels 128, same fmin/fmax/power; random 5 s segments (one 10 s model).
- Model / pretrain: CNNs hgnetv2b0, effnetb3ns, effnetv2s (2025 volodymyr checkpoint); SEDs 2x effnetv2s (one 10 s), eca-nfnet (2025 checkpoints); public Perch/ProtoSSM notebook (raunak, 0.949 public).
- Head / pooling: CNNs from ttahara's notebook; SEDs from tuckerarrants' notebook with head switched.
- Labels: public pseudolabels by Ali Memetoglu concatenated to train audio.
- Loss: focal BCE.
- Augmentations: mel mixup; SEDs and effnetv2s add 2023 2nd place set: one of white/pink/gaussian noise p 0.3, gain p 0.5.
- Schedule: 30 epochs, 5e-4 LR, one-cycle scheduler.
- PL / distillation: one round (public labels); Perch distillation disabled.
- Inference: 6 OpenVINO models, equal weights; 2.5 s shift TTA on 5 s models; 10 s model slides 10 s window with 5 s step and 2.5 s padding; 0.5/0.5 with Perch/ProtoSSM; no extra post-processing; runtime not stated.
- Reported effects: public PL took hgnet single from 0.881 to 0.934; 2025 checkpoints ~0.007 LB; singles 0.934 to 0.938; 6-model 0.943 public / 0.953 private; with Perch 0.957 public / 0.955 private; 0.6/0.4 ours/Perch would have scored 0.957 private.
- Did not work: RMS sampling or sampling from start; longer segments; CE, ASL, AUC loss; PL sampling ratios; second PL iteration; Perch logits in PL; background noise; own XC pretraining; Perch distillation; raw signal model.

#### 14. Dieter (0.95531)
- Front end: 32 kHz, 20 s clips (four 5 s outputs), 224 mel bins, n_fft 4096, fmax 16000; small branch hop 920.
- Model / pretrain: `tf_efficientnetv2_b3.in21k_ft_in1k` pretrained on XCL (main and small); Perch v2 ONNX for ProtoSSM branch.
- Head / pooling: main SED; small branch BirdNET-v3-style global/frequency/time attention neck + MC-dropout global head.
- Labels: soft PL from group-wise `blend` teacher (BirdNET V3 Aves specialist 55%, Perch ProtoSSM 35%, EffNetV2-B3 5%, raw mean 5% for Aves; Amphibia/Reptilia specialist 50/50; sonotype parent-gate experts EffNetV2-S, B7, ConvNeXt-Tiny 25% each); sonotype PL raised to power 1/0.65.
- Loss: BCE-style window and clip losses.
- Augmentations: SpecAugment; soundscape/train-audio forced mixup lambda clamped to [0.3, 0.7]; mixup_prob 0.5; soundscape_oversample 2.
- Schedule: EMA; epochs/LR not stated; soundscape-aware folds.
- PL / distillation: soft PL from blend teacher; no embedding distillation stated.
- Inference: SED branches OpenVINO, 20 s windows at 10 s stride; cached ProtoSSM artifact; histogram matching per class; weights Aves 0.72/0.18/0.10, non-Aves 0.40/0.10/0.50 (main/small/ProtoSSM); Perch branch post-processing: temperature, file-confidence, rank-aware scaling, adaptive delta smoothing, per-class thresholds; runtime not stated.
- Reported effects: no numeric ablations; "20 s SED context was consistently better".
- Did not work: trusting absolute CV; more public 0.950-style branches; high Perch/ProtoSSM weight on Aves; late rare-taxon sidecars; extra full SED branches over the CPU budget.

#### 16. goonew (0.95482)
- Front end: branch 1 n_mels 224, n_fft 2048, hop 512, fmin 50, fmax 14000, 10 s segments at 5 s hop; branch 2 n_mels 256, n_fft 2048, hop 64, fmin 60, fmax 16000, six 10 s pieces.
- Model / pretrain: `tf_efficientnetv2_s.in21k_ft_in1k` pretrained on BirdCLEF 2021 to 2025 data; `eca_nfnet_l0`; 2025 2nd place XC checkpoints for PL generation; Perch v2 ONNX + ProtoSSM v2 (d_model 320, d_state 32, 4 layers, 5.78M params), MLP probes (PCA 128, 58 classes), ResidualSSM (weight 0.35).
- Head / pooling: attention temporal pooling (clip + frame); branch 2 frame-max per 5 s window.
- Labels: online soft labels on train_audio windows; 75% train_audio / 25% soundscape batches; hard negatives weighted 3.0 (file-internal), 2.0 (same site-hour), 1.0 otherwise.
- Loss: source-balanced Focal BCE (branch 1); SoftAUCLoss with labelled-soundscape weight 5 (branch 2); ProtoSSM mapped-only distillation on 205 classes + pairwise hinge (weight 0.05, margin 1.0).
- Augmentations: MixUp, EMA; background-bed mixing p 0.1 after 2-epoch warmup with distance simulation (0 to 6 dB HF loss, low-pass 3000 to 6000 Hz), reverb (3 to 8 reflections), spectral EQ transfer, SNR 5 to 20 dB.
- Schedule: not stated beyond the 4-step branch 1 recipe; multi-seed models per branch.
- PL / distillation: step 3 online soft labels, step 4 soundscape PL; no Perch distillation in SEDs.
- Inference: rank ensemble of 3 branches + hierarchical taxonomy smoothing; Perch TTA shifts [0, +1, -1, +2, -2]; export for SEDs and runtime not stated.
- Reported effects (public / private): Perch reproduction 0.926/0.921; Perch v2 changes 0.932/0.928; + simple SED 0.934/0.930; + source-balanced focal + soft labels 0.943/0.940; + hard negatives 0.945/0.940; + PL and background bed 0.951/0.946; + NFNet Soft AUC 0.95586/0.95482.
- Did not work: dedicated sonotype model pretrained on Perch-similar external insect windows ("the LB kept getting worse"); Perch distillation and fine-tuning not pursued.

#### 17. BUET_Perceptron (0.95475)
- Front end: 128-bin log-mel; 5, 10 and 20 s crops depending on stage; other parameters not stated.
- Model / pretrain: ECA-NFNet-L0, EfficientNetV2-S (two BirdCLEF-pretrained lineages); RegNetY-016 and HGNetV2-B5 explored then dropped; Perch embeddings + 3-layer Mamba ProtoSSM (1.8M params, 4-head cross-attention, prototype readout).
- Head / pooling: attention-pooling SED head.
- Labels: site/hour prior logit weights 1.10 (texture) and 0.45 (event); four insect sonotype groups mirrored by max.
- Loss: BCE + Focal with light label smoothing.
- Augmentations: raw-waveform 50/50 mix of labelled audio with PL soundscape crops; confidence-weighted soundscape sampling.
- Schedule: ProtoSSM 30 epochs on "59 files"; SED schedule not stated.
- PL / distillation: OOF PL (stage 2), Noisy Student with power sharpening ~1.54 (EffNetV2-S) and ~1.67 (NFNet), zero below 0.005 (stage 3), then cross-family "cross-mutation" PL instead of same-family self-training.
- Inference: rank blend `0.60 x SED + 0.40 x Perch`; ProtoSSM 70 / MLP probe 30; export and runtime not stated.
- Reported effects (public / private): stage 1 0.906/0.920 (NFNet); stage 2 PL "+3.0 point" (NFNet 0.936/0.939); stage 3 NFNet 0.942/0.943; same-family round hurt 3 of 4; cross-mutation NFNet 0.943/0.945, EffNetV2-S B 0.948/0.938; SED ensemble ~0.955/0.953; + Perch 0.960/0.954.
- Did not work: same-family second self-training round; RegNetY-016, HGNetV2-B5 in ensemble.

#### 18. Win or lose? (0.95463)
- Front end: 32 kHz mono, 5 s chunks; SED-1 256 mels hop 512; SED-2 128 mels hop 512; SED-4 192 mels hop 768.
- Model / pretrain: EfficientNet-B0 (SED-1, Perch-distilled), EfficientNetV2-S / B0-style (SED-2), NFNet-L0 (SED-4, 4-model run only); Perch v2 + ProtoSSM (width 256, 3 SSM layers, state 16, site + hour, prototype + family heads) + MLP probes.
- Head / pooling: frequency GeM, 512-d bottleneck, attention over time.
- Labels: primary + secondary labels; non-S22 AUC tracked; event vs texture classes handled separately.
- Loss: `0.5 * BCE(clip) + 0.5 * BCE(max_frame)`; some variants focal BCE and label smoothing.
- Augmentations: class-frequency weighted sampling, background/no-call noise, SpecAugment, focal-focal and focal-soundscape MixUp.
- Schedule: not stated; focal StratifiedKFold, soundscape GroupKFold.
- PL / distillation: Perch 1536-d embedding projected to 512 by fixed random orthogonal projector, MSE head; PL from the second distilled single model (5 shards), sharpened `score ** 1.6`, used only for the Perch single model via 0.5/0.5 pseudo MixUp.
- Inference: OpenVINO XML in lots of 128 files with shared audio/mel cache; `0.5*sigmoid(clip) + 0.5*sigmoid(max_frame)`; kernels [0.20, 0.60, 0.20] event, [0.35, 0.30, 0.35] texture; equal-weight global percentile rank average; final file-level top-1 scaling; runtime not stated.
- Reported effects: V2S chain 0.918, 0.918, 0.924 (WRS 0.5), 0.919, 0.926 (top-1), 0.929 (full audio), 0.933 (class-type smoothing), 0.942 (bug fixed); Perch single 0.926 without PL, 0.923 with PL MixUp (better private per log); submissions 3-model 0.954/0.957, 4-model 0.954/0.955.
- Did not work: NFNet 4th branch did not improve private; 512-d Perch projection private -0.004.

#### 19. Arunodhayan (0.95452)
- Front end: 5 s, n_mels 256, hop 313, win 626, n_fft 2048, f_min 20, f_max 16000, resized to 256x256.
- Model / pretrain: tf_efficientnetv2_s.in21k_ft_in1k pretrained on 9,257 species (760,008 XC + iNat clips); HGUNet-SED; ProtoSSM on Perch embeddings (written as "1280-dim").
- Head / pooling: GeMFreq to AttHead (FC-1024, Conv1d attention x classification).
- Labels: +5 iNat clips each for 42 species under 5 samples; 95,336 soft PL segments; species below 0.1 zeroed; label smoothing 0.005.
- Loss: FocalBCE gamma 2.0, alpha 0.4.
- Augmentations: SpecAugment, XY masking, RandomFiltering p 0.5, soundscape background noise, PL audio mixup ratio 1.0.
- Schedule: AdamW backbone 1e-4 / head 2e-4, OneCycleLR 30 epochs warmup 5, batch 64, AMP, EMA 0.999, checkpoint soup; ProtoSSM SWA start 0.55, lr 3e-4, 70 epochs; A100 ~8 h per fold x 4 folds.
- PL / distillation: one PL set (v1 from the 0.930 model, avg_conf 0.861); no Perch distillation stated.
- Inference: OpenVINO FP32 (direct PyTorch conversion); SED 0.75 EffNetV2-S (4 folds, TTA) + 0.25 HGUNet (mixed TTA saves ~12 min); rank blend 0.65 SED / 0.35 Proto; 5 gates (noise suppression, temporal continuity, SED spike, sonotype mirroring, rare-class suppression); genus 0.15, class 0.05 smoothing; ~60 min total.
- Reported effects: 0.925 ImageNet; 0.930 bird pretrain; 0.938 soft PL; 0.946 bird + non-bird pretrain (+0.016); HGUNet blend 0.951; ProtoSSM 0.956; SWA ProtoSSM 0.958 (+0.007); HGUNet folds 0.959; TAX 0.960; unselected model 0.959 public and private.
- Did not work: PL from 0.946 model (0.914); 50 epochs + PL ratio 0.4 (0.937); FP16 OpenVINO (0.923); location priors; Gaussian smoothing; rank blend inside SED cell (timeout); same-backbone 3-model ensemble (0.943).

#### 21. ggkush, anilclaw team (nlztrk) (0.95403)
- Front end: Perch v2 frontend log-mel, 128 HTK bands, 60 to 16 kHz, 10 ms hop, 500 frames per 20 s clip, 32 kHz.
- Model / pretrain: Perch v2 (EfficientNet-B3 trunk, 1536-d) TF weights ported to PyTorch, fine-tuned end-to-end; partner is the strongest public pipeline.
- Head / pooling: frequency mean or learnable GeM (p init 3.0); AttBlockV2 (clip head for training, frame head for inference); auxiliary 5-way taxonomy head (BCE, weight 0.2).
- Labels: per-source class masks; secondary labels added by self-distillation where a species clears 0.95.
- Loss: ASL gamma_pos 0, gamma_neg 2, clip 0.
- Augmentations: waveform MixUp after RMS normalisation to 0.1, Beta(2,2), gain-preserving blend, multi-hot union, after 5-epoch warmup.
- Schedule: 20 epochs, batch 48 bf16, AdamW lr 5e-4 wd 1e-4, OneCycleLR 5-epoch warmup (pct_start 0.25), 7-fold MultiLabelStratifiedGroupKFold; top-3 epoch soup per fold then cross-fold soup.
- PL / distillation: soundscape PL with per-class threshold 0.95 plus file coverage filter (~5,400 files); one extra training run.
- Inference: TorchScript to ONNX to OpenVINO IR, async, about 20 min; 20 s windows at 5 s stride; smoother [0.1, 0.2, 0.4, 0.2, 0.1]; per-file top-k scaling; final `0.55 x rank(public) + 0.45 x rank(mine)`.
- Reported effects: own half ~0.947 public / ~0.942 private; public pipeline ~0.950 / ~0.943; blend ~0.962 / ~0.954; OOF macro-AUC ~0.97.
- Did not work: further training runs after the second "didn't improve the score".

#### 23. Natsume (0.95358)
- Front end: 5 s segments for distillation, 20 s context for supervised training; mel parameters not stated.
- Model / pretrain: timm backbones (`hgnetv2_b0`, `hgnetv2_b3`, `seresnet`) distilled from Perch V2.
- Head / pooling: LSE pooling head.
- Labels: 2026 train_audio + labelled train_soundscape.
- Loss: distillation MSE; supervised loss not stated.
- Augmentations: none during distillation; supervised: waveform mixup p 1 alpha 1.5, time shift, FilterAug.
- Schedule: not stated.
- PL / distillation: MSE embedding distillation on 2026 train_audio + train_soundscape and 2025 train_soundscape; PL from seed ensemble.
- Inference: seed ensemble of hgnetv2_b0/b3 + seresnet; export and runtime not stated.
- Reported effects: single `hgnetv2_b0` 0.942 public / 0.955 private; PL + ensembling 0.953 to 0.954 public; seresnet raised private to 0.956 (as written; API final private 0.95358).
- Did not work: PL gave little private gain.

#### 25. Tucker Arrants (0.95326)
- Front end: "higher mel spectrogram parameters" than the shared Distilled SED notebook; values not stated.
- Model / pretrain: Perch v2 MSE-distilled backbones ("larger backbones"); FiLM site/time model (dawn/dusk/night buckets); 2025 2nd place backbone fine-tuned without distillation.
- Head / pooling: "threepool" head: softmax over mean, max and attention (tanh removed).
- Labels: per-file normalised confidence weighting of pseudo windows; taxon-matched focal/pseudo pairing in round 1.
- Loss: not stated.
- Augmentations: Noisy Student MixUp with pseudo soundscapes, exposure 25% rising to 75%.
- Schedule: round 1 25 epochs, final rounds 40 epochs.
- PL / distillation: 5 PL rounds, power 1.5 to 1.7; MSE distillation also from deeper Perch layers.
- Inference: equal-weight ensemble of distilled models, FiLM model, 2025 backbone model; 5-tap Gaussian smoothing in probability space; export and runtime not stated.
- Reported effects: single model 0.921 to 0.937 over 5 rounds; Gaussian smoothing "0.005–0.008" boost (quoted as written, en dash range); 2025 backbone model ~0.91 alone but helped ensemble.
- Did not work: diversity from mel/backbone changes only; site/hour logit priors dropped once FiLM was in.

#### 26. The Mythos of Sisyphus (0.95314)
- Front end: 32 kHz, 15 s tile with three 5 s contexts, n_fft 1024, hop 320, n_mels 128, fmin 20, fmax 16000, power 2.0, top_db 80, z-score + min-max.
- Model / pretrain: 2x ConvNeXtV2, HGNetV2-B0, 3x NFNet-L0 (ImageNet; Perch MSE distillation for initialisation); 2 ProtoSSM models; EfficientNet-B0 texture specialists on external data.
- Head / pooling: GeM frequency pooling, Linear 512 + ReLU + Dropout, Conv1d classifier, LSE temporal pooling with learnable beta.
- Labels: soft PL; sonotype mirroring; per-taxon temperatures Aves 1.10, texture 0.95.
- Loss: soft BCE focal / soft CE variants.
- Augmentations: random 15 s crops, waveform mixup / PairMix, light SpecAugment, drop_path.
- Schedule: AdamW, lr about 1e-4 to 5e-4, cosine / warm restarts, about 30 epochs with early stopping, batch 32 or 64, 5 folds.
- PL / distillation: leak-free per-fold PL, file-uniform sampling, PL1 and PL2.
- Inference: OpenVINO CPU with weight-only INT8; Perch FP16 ONNX; full-file mel once; z-score calibrated logit blend, ProtoSSM weight 0.475; day/night, Amphibia month prior, file confidence, per-taxon smoothing; runtime not stated.
- Reported effects: texture specialist +0.001 to 0.002 AUC; PL "about 0.003–0.005+" (as written); private 0.953 vs best 0.954.
- Did not work: ClipMix at 5 s boundaries, soundscape background SNR mixing, per-mel-band filtering (dropped); hard day/night suppression.

#### 27. RB, AK, S (0.95313)
- Front end: not stated.
- Model / pretrain: RegNetY-032 (PL), HGNetV2-B4, EfficientNet-B0, HGNetV2-B4 diversity; teachers ConvNeXtV2-tiny, ECA-NFNet-L0, SEResNeXt26t; Perch/ProtoSSM from a public kernel.
- Head / pooling: SED with clip-level and frame-max outputs.
- Labels: all 66 labelled soundscape files in every fold; ProtoSSM on fully labelled files only.
- Loss: clip + frame-max BCE; MSE to Perch 1536-d embeddings; cosine logit KD from CNN teacher; PL positive-only masked BCE weight 0.05.
- Augmentations: not stated.
- Schedule: 3 folds on focal audio for checkpoint selection; rest not stated.
- PL / distillation: PL only for M1 (HGNetV2-B6 + B3 proposers, SEResNeXt26t veto, 5% of steps, delayed); Perch embedding distillation on labelled and unlabelled audio.
- Inference: OpenVINO IR SEDs (13 checkpoints) + Perch ONNX, shared log-mel; smoothing 0.2/0.6/0.2; per-class rank fusion with weights 0.18/0.18/0.18/0.06/0.40; "nearly the entire 90-minute CPU budget".
- Reported effects: not stated in the writeup (overview: private 0.953).
- Did not work: naive probability averaging ruled out.

### Per-writeup technique blocks, private rank > 30 and unranked (22 writeups)

Ranks are API private ranks from the leaderboard script (private n = 4095); where the title states a different rank it is noted. Ranked writeups are ordered by API private rank, then the four unranked solution posts. Two other unranked posts in the index are organiser announcements, not solutions, and get no block: 702627 (working-notes winners: Banthia/Morelli/Kapoor and Masquelier) and 705051 (Kaggle recap: 14,233 registrations, 5,013 participants, 4,084 teams, 151,771 submissions).

#### 32 Nakamatsu Bird Lab (33th place solution with manual data cleaning)
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/33th-place-solution-including-manually-data-cleani (discussion 704445). Title and body say 33rd (Private 33 / Public 1001); API private rank 32 (0.95210), public rank 963 (0.95063).
- **Front end (own CNNs):** sr 32000, n_fft 2048, win_length 626, hop_length 313, n_mels 256, f_min 20, f_max 16000, power 2.0, center true, reflect padding, htk mel scale, slaney norm, top_db 80, min-max normalisation, native resolution (no 256x256 resize). Clip length: not stated.
- **Backbones:** EfficientNetV2-B3 student (two variants); teacher = probability average of EfficientNetV2-B3 / ConvNeXt-base-384 / eca_nfnet_l0. nfnet_l1 "stronger but incompatible with the 90-minute inference budget", kept only as teacher candidate. Third member: public ProtoSSM on frozen Perch v2 embeddings (1536-d), marynaborovska's "Two-Pass SSM + Advanced PP" notebook used "almost verbatim" (they fixed a self-introduced site-prior indexing bug and the MLP port).
- **Head / loss:** LSE pooling head + BCE, no Perch distillation. SED head, GeM pooling, aux loss, ASL and Focal BCE all tried and dropped.
- **Label handling / data cleaning:** Silero VAD over all train_audio, then a custom Tkinter tool to review ~1,050 files by hand: 385 excluded, human-voice secondary label added to 245, ~200 trimmed. Human voice learned as a 235th class. Full stack Public +0.002 / Private +0.003; exclusion alone Public −0.005 (Private ±0); trimming Public +0.003 / Private −0.001; voice label Public +0.003 / Private +0.004. Classes with N<4 replicated into every fold: Public +0.003 / Private +0.009.
- **Pseudo-labelling:** multi-stage Noisy Student, soft pseudo-labels on unlabeled soundscapes injected via a separate batch, iterated. Off vs on: teacher 0.910 / 0.909 to student 0.919 / 0.926 (Public +0.009 / Private +0.017). Final CNN #1 standalone 0.927 / 0.939. CNN #2 instead mixes pseudo soundscape audio into train_audio waveforms at constant 0.5 weight (max label), standalone 0.913 / 0.928.
- **Augmentations:** waveform MixUp with soundscapes (CNN #2). Background-noise / ESC-50 and spec-space mixup did not work. Other parameters not stated.
- **Training schedule:** epochs, LR, optimizer, batch: not stated. Folds used (rare-class replication), count not stated.
- **Inference / ensemble:** rank-mean of ProtoSSM 0.50 (0.930 / 0.926), CNN #1 0.40, CNN #2 0.10; ensemble 0.950 / 0.952. Each model carries its own post-processing: probability-space temporal smoothing then top-N species filter (Public +0.009 / Private +0.011; probability space beat logit space). ONNX/OpenVINO, TTA, stride, runtime: not stated. Zero teacher overlap with the SSM (a CNN whose teacher contained the SSM went from +0.006 standalone to −0.006 in the blend).
- **Validation:** OOF macro-AUC on labeled soundscapes "correlated poorly with the hidden test", so decisions were made on public LB.
- **Did not work:** 10 s / 20 s windows; SSM multi-seed / seed ensembles / per-class fusion / SSM pseudo-labels; distilled SED in the blend (redundant). Post-hoc: z-score mel with hop 512, removing top_db clipping and VAD trimming were negative on public but positive on private; a lower SSM weight was private-optimal (0.953).

#### 57 Alexander Gremyakov (57th place writeup)
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/57th-place-writeup (discussion 704426). Private 0.94871, public rank 85 (0.95346); writeup displays private 0.948 / public 0.953.
- **Front end:** Perch embeddings for the core; own attention SED used "low-resolution mel features"; a later variant used 256 mels, n_fft=4096, hop=512. Sample rate, fmin/fmax, clip length: not stated.
- **Models:** public Perch + ProtoSSM + ResidualSSM / MLP corrections ("sparse guarded updates"); BirdNET+ V3 preview converted to ONNX; Tucker Arrants' public distilled SED ONNX (4 EffNet/GeM SED ONNX files = the 80% EffNet component, 1 continued NFNet SED ONNX = the 20% component).
- **BirdNET mapping:** BirdNET+ V3 outputs mapped to 234 labels by exact species match, else genus-level proxies. A BirdNET lift required high BirdNET rank, agreement from ProtoSSM or SED, class-wise reliability weights, caps or exclusion for fragile classes and exact sonotypes, and clipped final movement.
- **Head / loss (own SED):** simple attention pooling, softmax CE on train audio + labeled train soundscapes; multi-head attention variant "pushed the score closer to 0.9" but cost inference time. Not in the final blend as far as stated.
- **Augmentations, schedule, pseudo-labelling:** not stated.
- **Inference / post-processing:** core blend + BirdNET agreement refine + "stronger class-wise BN3 pressure"; NFNet used only as a small class-restricted delta to keep runtime low; then taxonomy smoothing, soft site / pseudo-prior hedge, sonotype and watchlist caps. Runtime: not stated.
- **Reported effects:** BirdNET+ V3 gave "the largest visible jump" (number not stated); hedges did not change the displayed score beyond three decimals; neutralised taxon temperature/boosting "didn't affect public LB much".
- **Did not work / avoided:** broad graph or co-occurrence smoothing ("regressed badly on the leaderboard"); hard site routing ("public-score negative"); broad ProtoSSM pseudo-chain replacement (local CV up, public unstable).

#### 60 Musa Peker (BirdCLEF 2026: A Multi-Branch Ensemble Solution (60th Place Private LB))
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-a-multi-branch-ensemble-solution-6 (discussion 704310). Private 0.94846, public rank 48 (0.95521); writeup states 0.955 public / 0.948 private, 60th (matches API).
- **Front end:** not stated (mel parameters, sample rate, clip length absent). Soundscapes split into 12 slots of 5 s for pseudo-labels.
- **Branches (6):** Perch + ProtoSSM / ResidualSSM anchor with site and hour priors, MLP probes, OOF calibration, threshold scaling, temporal smoothing; retrained Distilled SED (Tucker Arrants' notebook, code reorganised and corrected); EfficientNet-B1 initialised from `DBD-research-group/EfficientNet-B1-BirdSet-XCL`; pseudo-labelled EfficientNet-B1; EfficientNet-B0 Noisy Student diversifier (one fold); single-fold EfficientNet-B0 SED.
- **Head / loss:** not stated.
- **Pseudo-labelling:** labels from the author's own 0.952-public notebook. For the B0 Noisy Student, low-confidence pseudo labels trimmed, confidence-based sampling weight, labelled audio mixed with pseudo-labelled soundscape chunks.
- **Augmentations / schedule / folds / LR / batch:** not stated.
- **Inference:** Distilled SED as multiple ONNX folds with time-shift TTA, clip-level and framewise predictions combined. Blend in rank space: main blend (ProtoSSM, SED, CNNs), then "biological / temporal gating rules", B0 Noisy Student as small diversifier, conservative pseudo-EffNet side correction, genus/class taxonomic smoothing last. Weights "mostly selected from LB behavior"; no proper parameter optimisation. Runtime: not stated.
- **Reported effect:** no per-technique numbers. Three unselected notebooks scored 0.950 private.
- **Did not work / regrets:** LB-driven weight choice "likely introduced some overfitting"; no offline weight or gating search.

#### 74 🐣yukiZ🐣 (LB 30th/PB 74th Sol. | [Unresolved]"Insecta" Coin-Toss level CV.)
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/lb-33thpb-80th-sol (discussion 704293). Title says LB 30th / PB 74th (the URL slug says 33th/80th); API private 74 (0.94718), public 30 (0.95677).
- **Speed work:** sped the public Perch v2 + ProtoSSM notebook from using the entire 90 minutes to "23 minutes" while keeping reproducibility (discussion 686457). BirdNET+ V3.0 preview (11,000 classes, 32 kHz) tried in training "in various ways" but Perch v2 was more accurate.
- **Model (1) Perch SSM:** 60 s split into 12 x 5 s windows; Perch logits + 1536-d embeddings. Stream A: bidirectional Light ProtoSSM over the 12 embeddings. Stream B: site/hour priors on Perch logits + MLP over embedding PCA and neighbour-logit statistics (prev, next, mean, std). Streams averaged by class type (Perch-mapped or not); ResidualSSM predicts the residual. Post: file-confidence scaling, per-taxon temperature, isotonic-regression thresholds.
- **Model (2) Perch-distilled SED:** EfficientNet-B0 backbone trained only by MSE to Perch's 1536-d embedding; classification head on `h.detach()` (stop-gradient). Head: GeMFreq, 1280 to 512 bottleneck, tanh-softmax attention SED pooling. Labels: 234x234 taxonomy matrix (0.3 same genus, 0.1 same family) multiplied into targets. Loss: ASL with gamma_neg=4, gamma_pos=1, clip=0.05.
- **Augmentations (2):** gain jitter -10 to +10 dB; cyclic time roll; pseudo-Brownian noise (cumsum of white noise) at SNR 5 to 20 dB; time and frequency masking at 100% probability; class-aware low-pass disabled when insects are in the batch; frequency-mask width halved (10 to 5) for insects; Focal-Focal MixUp and Focal-Soundscape MixUp (soundscapes restricted to other folds), with either max labels or soft labels thresholded at MIXUP_THETA.
- **Model (3) pseudo-label SED:** regnety_008 backbone, same stop-gradient Perch distillation, GEMFreqPool p_init 3.0, attention SED head. Pseudo labels from models (1)+(2) only: per class top K=300 5 s segments, discarded if probability < 0.9, hard 1.0 labels. StratifiedKFold n_splits=5 on class x is_pseudo (classes with < 5 merged). Augs: librosa pitch shift and time stretch, 1/f pink noise, 100% time/frequency masking; Mixup alpha=5.0, lam = max(lam, 1-lam), label threshold 0.5, Perch target embeddings mixed at the same ratio.
- **Training schedule (all):** epochs, LR, optimizer, batch: not stated. Front end (sample rate, n_mels, hop, fmin/fmax): not stated.
- **Inference:** OpenVINO for SED windows; overlap stride = CHUNK // 2 plus 3x cyclic shift TTA (0, CHUNK/3, 2*CHUNK/3), "TTA was very effective" but limited to 3x by time. Post: class-specific temperature for texture taxa (coqui, cicipe, cricke, e.g. 2.0), 1D Gaussian smoothing over time, geographic prior from train.csv, file-level confidence scale, rank-aware scaling, adaptive delta smoothing, per-class thresholds.
- **Blend:** percentile-rank blending of ProtoSSM and SED V1 to V3; "Proto Temporal-Continuity Rescue" (kernel over offsets -3..3; when xctx > 0.88, rank_proto > 0.75 and p_sed < 0.12, mix 0.15 of max(rank_proto, xctx)); sonotype mirroring (group max copied to members); Amphibia/Mammalia weak signals below file mean + 0.05 multiplied by 0.9; taxonomy smoothing alpha_genus 0.30, alpha_class 0.05. Weights and runtime: not stated.
- **Insecta experiment (not shipped as a gain):** baseline per-taxon CV Aves 0.8960, Amphibia 0.8452, Insecta 0.5488, Mammalia 0.9744. BiGRU block after the bottleneck: Insecta 0.6431 (Aves 0.8273, Amphibia 0.8103, Mammalia 0.9334). SE block + self-conditioned FiLMv2 from the distilled embedding: Insecta 0.6974 (Aves 0.8251, Amphibia 0.8062, Mammalia 0.9849). An Insecta-only weighting in the ensemble did not raise LB.
- **Reported per-technique LB deltas:** not stated.

#### 96 Auto-Claude-Code-Rui (96th Place Solution: Only Claude Code + custom harness)
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/96th-place-solution-only-claude-code-custom-har (discussion 705281). Private 0.94558, public rank 76 (0.95390); writeup reports "Final public LB 0.953". Report written by Claude Code (claude-opus-4-6 / 4-7) via a custom harness, ~30 days autonomous.
- **Front end ("melc", non-Perch branch):** `MelSpectrogram(n_mels=128, hop=512, fmin=20, fmax=16000, norm='slaney')` + `AmplitudeToDB(top_db=80)` + learned `bn0`; 10 s train / 5 s windows. Sample rate and n_fft: not stated (Perch side is 5 s / 32 kHz). Replacing the initial `hop=64 / fmin=60 / n_mels=256` front end moved single-SED LB 0.84 to 0.871 (listed as +0.032).
- **Branch A, Perch anchor (weight ~0.90):** frozen Perch v2 1536-d embedding; ProtoSSM v5 (d_model 256, 3 bidirectional selective SSM layers, d_state 32, dropout 0.12, 2 prototypes, 8-head cross-attention to site/hour embedding), 80 epochs, AdamW lr 8e-4 / wd 1e-3, cosine restarts T0=20, time-axis Mixup α0.4 + CutMix 0.3, Focal γ2.5, label smoothing 0.03, KD weight 0.15 vs Perch, SWA from 0.65 of training; plus an MLP head averaged in. PP v6: lambda_prior 0.65, rank_aware_scaling power 0.65, taxonomy smoothing genus 0.15 / class 0.05, insect damping (ALPHA_GENUS Aves 0.20 / Amphibia 0.22 / Insecta 0.04). Proxy 0.9823; raw Perch logits 0.737.
- **Branch B, non-Perch (weight ~0.10):** Sydorskyy BC2025-2nd whole-Xeno-Canto-pretrained `tf_efficientnetv2_s.in21k` (lr 5e-4, ASL, soundscape-val early stop, SWA 0.5, no pseudo; val 0.8912, LB standalone 0.887) and `eca_nfnet_l0` (key remap, lr 3e-4; val 0.8855). Own `tf_efficientnetv2_b0` pretrained inside the finetune model on 1383 XC classes (104k files, 14 epochs, SWA) with softmax CE (ASL/BCE "degenerate" at 1383-way single-label), then ASL finetune: val 0.8828.
- **Loss:** ASL for non-Perch finetunes; Focal γ2.5 + KD for ProtoSSM.
- **Pseudo-labelling:** none in final; "iter-2+ regresses", ceiling one pass.
- **Folds / batch:** 5-fold for own b0sed; batch not stated.
- **Inference:** ONNX on CPU; per-column percentile-rank blend `(1-W)·rank(Perch) + W·rank(nonPerch)`, ranks output directly. W sweep: 0.10 to 0.953, 0.15 to 0.952, 0.20 to 0.951, 0.30 to 0.946, 0.40 to 0.948 (proxy wrongly preferred W≈0.55). Per-row ranking with `* max()` re-conversion had capped a sidecar at 0.932. Wall-clock budget, fold cap `NP_MAX_FOLDS=3`, fold-back to Perch on overrun; v2s at 4.2 s/file. Final picks: Perch + v2s + eca_nfnet 3-way (0.953) and Perch + eca_nfnet @ W0.10 (0.952). Full 3-way and 4-way timed out blank.
- **Runtime claim conflicts with the stated limit:** the writeup says CPU kernels get "a 9-hour budget" and that the Perch pipeline "eats ~7h of the 9h CPU cap"; this contradicts the 90-minute CPU limit in the brief (**UNVERIFIED**). It also says "1×L20" while citing "8 GPUs" and a "16-job fleet" (**UNVERIFIED** hardware).
- **Score history (public):** 0.897 (own 25-model ensemble) to 0.942 (fork of public notebook, +0.045) to 0.945 (2-seed ProtoSSM; 4-seed regressed to 0.941) to 0.947 (5-shift TTA, mapped/unmapped first pass, finer thresholds) to 0.949 (file_confidence_scale + rank_aware_scaling + adaptive_delta_smooth) to 0.950 (eca_nfnet sidecar at 10% rank) to 0.951 (own B0 ctrlB at W0.10/0.20) to 0.953.
- **Did not work:** own ensemble polishing (CV to ~1.0, LB flat); single SED as primary (val 0.917 to LB 0.761; val 0.9875 to 0.839); distillation without stop-grad (val 0.978 to LB 0.816); first own XC pretrain (proxy -0.07); bare `except: return zeros` decode bug on 47k files; prob-space 25% blend to 0.939, logit-space 20% to 0.948; internal-cell blends / stacked PPs -0.002 to -0.011. CV: random-window R²≈0.006; 19-anchor x 27-scheme study Spearman ≈ 0.52.

#### 110 Taimo (🥈 BirdCLEF+ 2026, 118th Place Silver Medal Solution (Public 0.9514 / Private 0...)
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-118th-place-silver-medal-solut (discussion 704609). Title and body say 118th; API private rank 110 (0.94478), public rank 196 (0.95136). Best unselected private 0.94525 (selection cost 0.00047).
- **Front end (CNNs):** log-mel, sr=32000, n_fft=2048, hop=512, n_mels=256, fmin=20, fmax=16000, 5 s crops.
- **Backbones:** timm `eca_nfnet_l1` (~41 M, pretrained) solo 0.928; `dm_nfnet_f0` (68 M) same recipe, solo 0.918 "but less correlated". Perch/ProtoSSM cell (public 0.949 notebook) trained inline in the kernel on ~708 labeled soundscape windows: LightProtoSSM d_model=128, 2 SSM layers, 2-head cross-attention, 12 Perch windows; per-class sklearn MLPs on 70-D features (64-PCA + 6 hand features); ResidualSSM; SED.
- **Head / loss:** SED attention head, clipwise/framewise 0.5/0.5; Focal BCE α=0.25, γ=2.0.
- **Pseudo-labelling / distillation:** three single-model teachers on train_audio; softmax outputs averaged, sharpened `prob^1.54`, kept max prob > 0.5, only files with all 12 windows: 3,593 files / 57,620 segments. Gap filling with `DEFAULT_PROB=0.004274` hurt. Student as 4th teacher: -0.008 (ep20) / -0.010 (ep15) public. Perch v2 embedding KD only (logit KD off), `mean_linear` to normalised 1536-D; pseudo loss weight 0.4, `pseudo_use_all=true`.
- **Augmentations:** dataset-level mixup, 3-way cross-source (focal-focal p=0.5, focal-sc, sc-pseudo p=0.5), `hard_union` labels; SpecAug freq 3x10 / time 3x20, each p=0.3; drop_path 0.15.
- **Training schedule:** AdamW lr 5e-4, cosine, 1 warmup epoch, backbone_lr_scale 0.1, wd 1e-2, 15 epochs full_train, batch 20 on RTX 4090, SWA last_n=3. Batch mix focal 0.6 / soundscape 0.2 / pseudo 0.2.
- **Inference:** ONNX Runtime CPU. Post: `overlap_average_max_delta`, file-level top_k=2, rank-aware power=0.5, delta-shift smooth alpha=0.15. Per-class rank-pct blend 0.75 / 0.15 / 0.10. Writeup says "within the 9 h kernel budget", which conflicts with the brief's 90-minute limit (**UNVERIFIED**). Measured runtime: not stated.
- **Did not work (public LB):** ESC-50 / nocall background-noise aug -0.012; BirdCLEF 2025 train_audio raw -0.012, taxonomy-filtered 41 species -0.002; eca_nfnet_l0 underfit, l2 / f0 overfit, transformer backbones transferred poorly; offline ProtoSSMv2 (d_model 256, 3 layers, 4 heads, 50:50 real:pseudo) matched 0.948 but did not beat the inline cell.

#### 115 DTeam (ProtoSSM + SED Blend & Why Rank-Space Taxonomy Smoothing is a Trap)
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/protossm-sed-blend-and-why-rank-space-taxonomy-smo (discussion 704395). Private 0.94447, public rank 1182 (0.95021). Writeup claims a "+1110 place shake-up"; API gives 1182 to 115 = 1,067 places.
- **Front end:** Perch embeddings (implied by ProtoSSM; not detailed). Mel, sample rate, clip length: not stated.
- **Models:** ProtoSSM Stage 1 (5-fold on all labeled soundscapes, from kamongi's ProtoSSMV2 code); Stage 2 (5-fold, + 34 pseudo-labelled soundscape files from Stage 1); Stage 1+2 blended in logit space then a 5-fold ResidualSSM; Tucker Arrants' public distilled SED ONNX; CatBoost multi-class model for 5 tricky classes (features not stated).
- **Head / loss / augmentations / schedule:** not stated.
- **Post-processing:** in probability space after ResidualSSM: per-taxonomy temperature, taxonomy smoothing, temporal smoothing, top-1 power file-level scaling. Then grouped, difference-based rank-space blend with SED; CatBoost added; public-notebook tricks plus custom row-wise noise suppression.
- **Reported effects:** taxonomy smoothing in rank space: public 0.950 / private 0.938 ("worse than our baseline without smoothing"); in probability space: 0.949 / 0.944. Rank blend mapped back to probability then smoothed: 0.945 / 0.943. ProtoSSM Stage 1 alone 0.930 / 0.930; + Stage 2: 0.934 / 0.929. Post-deadline without Stage 2: 0.948 / 0.946.
- **Inference runtime / ensemble weights:** not stated.
- **Did not work:** ProtoSSM pseudo-labelling ("a futile effort that led to overfitting"); rank-space taxonomy smoothing.

#### 127 Mehmet Özer (126th Place Solution, EfficientNet-B0 SED + Perch Distillation)
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/135th-place-solution-efficientnet-b0-sed-perch (discussion 704504). Title says 126th (URL slug says 135th); API private rank 127 (0.94408), public rank 791 (0.95087). Code: https://github.com/ozermehmett/birdclef-2026-126th
- **Front end:** 5 s at 32 kHz mono (int16 cache normalised by absmax, ~15 GB); MelSpectrogram 256 mels, n_fft=2048, hop=512, fmin=20, fmax=16k; AmplitudeToDB top_db=80; per-sample normalisation.
- **Backbone:** `tf_efficientnet_b0.ns_jft_in1k`; ConvNeXt-Tiny used only as a pseudo-label teacher (3-4x slower on CPU).
- **Head:** distillation branch GAP + Linear to 1536-d, MSE vs frozen Perch v2 (ONNX, CUDA I/O binding); SED branch on stop-gradient features: GeMFreqPool (p init 3.0), Dropout + Linear(512) + ReLU + Dropout, att + cla 1D conv heads.
- **Loss:** 0.5·BCE(clip) + 0.5·BCE(frame_max) + 1.0·MSE(distill, perch). R1 also used Supervised Contrastive loss with a 4096-entry Perch-embedding memory bank and hard-negative mining.
- **Label handling / validation:** 66 labeled soundscapes (708 windows) for train/val, ~10,592 unlabeled for pseudo-labels. Checkpoint metric = macro AUC excluding site S22 ("ns22") because S22 labels are noisy.
- **Augmentations:** Focal-Soundscape MixUp, beta α=0.4. SpecMix, CutMix-freq, ±1 s time shift: no improvement.
- **Pseudo-labelling rounds:** R2 Noisy Student from R1 5-fold ONNX, power γ=2.0, p95 per-class threshold (F1 +0.045, F0 -0.022); R5 SWA from epoch 30; R6 ConvNeXt-Tiny; R7 ConvNeXt + R1 pseudo; R8 B0 on R7 ConvNeXt soft targets (F3 +0.020). Final = best per fold: R1, R2, R1, R8, R5; mean ns22 0.9180 (hybrid with ConvNeXt 0.9196).
- **Training schedule:** epochs, LR, optimizer, batch: not stated (SWA from epoch 30 implies 30+ epochs).
- **Inference:** yukiZ's public ProtoSSM + MLP probes notebook with own ONNX SED swapped in; 60/40 rank blend. Hybrid ConvNeXt+B0 5-fold timed out (~5 h); 4-fold 87 min, 0.949; B0 5-fold 0.949 (final). "Score sat at 0.949 regardless of what I changed on the SED side."
- **Reported effect:** "Perch distillation was the single biggest boost" (number not stated).
- **Did not work:** ASL (gamma_neg=4, gamma_pos=0), Focal (gamma=2.0), InfoNCE and hard InfoNCE + MSE distillation, label smoothing 0.05 (slight degradation), SWA at scale, ConvNeXt in final ensemble (timeout), MLP probe tuning with min_pos=2 (timed out).

#### 129 Kirderf (🥈BirdCLEF+ 2026, 128th Place Solution Writeup)
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-136th-place-solution-writeup (discussion 704306). Title says 128th (URL slug says 136th); API private rank 129 (0.94405), public rank 205 (0.95126). The writeup's "Final Score: 0.951" is the public LB.
- **Front end:** 5 s windows at 32 kHz from a waveform cache; Perch v2 1536-d embeddings. No own mel front end.
- **Models (all public notebooks, all Perch v2):** Model_22 = yukiZ's Perch + ProtoSSM + ResSSM reproduction (LB ~0.928); Model_51 = Derek's exp019, Perch MLP with `rank_aware_scaling(power=0.6)` (LB ~0.949); Model_74 = Yaroslav's "v6 replay" Perch MLP (LB ~0.949).
- **Head / loss / augmentations / schedule / pseudo-labels:** not stated (no own training described).
- **Ensemble:** power-3 blend `0.020 * s22**3 + 0.013 * s51**3 + 0.967 * s74**3`, then taxonomy smoothing genus α=0.15, class α=0.05.
- **Reported effects:** power blend "+0.002 over naive blend"; naive rank-average "Regressed to 0.949"; taxonomy smoothing "Small but consistent gain" (no number).
- **Inference runtime / ONNX:** not stated.
- **Did not work:** naive rank averaging; more Perch variants (highly correlated); BirdNET sidecar with per-class OOF gating built but not shipped.

#### 138 payanotty (137th place solution, ProtoSSM + 3 SED models ensemble(Private 0.94386))
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/137th-solution-protossm-3-sed-models-ensemblep (discussion 704929). Title says 137th; API private rank 138 (0.94386), public rank 42 (0.95562). Writeup: public ensemble 0.955, private 0.944.
- **Front end:** 5 s log-mel; the final convnext-tiny used a 10 s window turned into a mel then split into two 5 s units. Sample rate, n_mels, hop, fmin/fmax: not stated.
- **Models:** public ProtoSSM pipeline on Perch embeddings used as-is (public 0.931); SED models efficientnet-b0 (public 0.913), convnext-tiny (0.928), mobilenet-large (0.922). Pretrained weights: not stated.
- **Head:** CNN frame features, attention pooling to 234 sigmoid outputs.
- **Loss:** not stated.
- **Data / labels:** for train_soundscape records with empty secondary labels, extra records with pseudo secondary labels created by overlaying audio clips (primary and pseudo-secondary kept disjoint; one combination set only, more "worsened the CV and LB"). External Xeno-canto API v3 records for competition species, 5 s segments from recordings with `start_time` / `end_time`; overlaying XC with official audio did not help. XC improved single-model LB "slightly".
- **Pseudo-labelling:** pseudo-label mixup from a past BirdCLEF solution (soft labels on unlabeled / soundscape audio mixed in). Single-model LB sometimes dropped, ensemble gain "very good".
- **Schedule / folds / LR / batch:** not stated. Folds were "close to a complete site separation", so CV did not match LB.
- **Inference / ensemble:** rank average / weighted average of ProtoSSM + 3 SED, chosen from ~20 candidates by public LB, preferring low OOF correlation. Inference limit allowed at most three SED types. Runtime and ONNX/OpenVINO: not stated.
- **Did not work:** improving ProtoSSM training ("the LB barely moved"); XC overlay augmentation; expanding pseudo secondary-label combinations.

#### 150 Blue Bird of Happiness (149th Place Solution (Private 0.94352))
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/149th-place-solution-private-0-94352 (discussion 704834). Writeup says private rank 149, private 0.94352, public 0.95036; API private rank 150 (same score), public rank 152 (0.95188). The writeup's public 0.95036 differs from the API's 0.95188 (**UNVERIFIED** which submission).
- **Front end:** 5 s chunks; SED folds 0-2 256-mel, custom folds 3-4 128-mel. Center-5-second focal waveform cache (saved ~20 min of loading, "slightly improved single-model scores", possible earlier overfitting). Sample rate, n_fft, hop, fmin/fmax: not stated.
- **Models:** Perch-based anchor (internals not described); SED folds 0-2 EfficientNet-B0 family (public distilled SED baseline resources); custom fold 3 EfficientNetV2-S ImageNet-21K init (epoch 18 checkpoint); custom fold 4 NFNet-L0 (epoch 10, clip / framewise-max blend 0.7 / 0.3). Both custom folds use "pseudo-replace training".
- **Head / loss:** clip logits + framewise logits, blended per fold with framewise max; loss "BCE / Focal family".
- **Experiments not in the main branch:** own XC pretrain of EfficientNetV2-B0 on a 6 s HF/Xeno-canto mel cache, CE + label smoothing, 6 epochs, AdamW, warmup + cosine, SpecAugment; EfficientNetV2-B0 from that init with Perch v2 1536-d embedding distillation, 5 s, 256 mels, 25 epochs, ONNX: LB 0.913 to 0.922, not complementary enough.
- **Schedule / batch / LR (main SED):** not stated.
- **Inference:** Kaggle CPU, no GPU; custom SED as OpenVINO IR. Main = 0.60 rank(Perch anchor) + 0.40 rank(SED); auxiliary branch added directly at 0.0305 (main 0.9695). Taxonomy smoothing genus 0.15, class 0.05. SED high-tail rescue: base weight 0.55, sonotype 0.375, donor rank threshold 0.95, bottom 2.5% low-confidence rows removed; Amphibia, Mammalia, Reptilia protected; sonotype overrides. Runtime: not stated.
- **Reported effects:** no per-technique numbers besides the 0.913 to 0.922 V2-B0 branch.
- **Did not work:** replacing the B0 SED baseline with XC-pretrained V2-B0; adding similar SED branches globally (public up, private risk); more folds alone; strong taxonomy smoothing; broad pseudo-label retraining ("powerful but fragile").

#### 168 junicus (EoS9 + V68 NFNet Add-on: AI-Assisted BirdCLEF+ 2026 Experiments)
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/eos9-v68-nfnet-add-on-ai-assisted-birdclef-202 (discussion 704364). Private 0.94308, public rank 124 (0.95256); writeup reports public 0.952 / private 0.943.
- **Base:** public EoS9 ensemble notebook (~0.950 public in the author's runs): Perch/ProtoSSM-style inference, distilled SED, rank-aware blending, taxonomic smoothing.
- **Own model (V68):** NFNet-based SED trained separately, exported to ONNX for CPU, inserted into the EoS9 Model_74 path. Front end, pretrained weights, head, loss, augmentations, schedule: not stated.
- **Pseudo-labelling / distillation:** not stated.
- **Inference / ensemble:** `V68_WEIGHT = 0.50`, `V68_FOLDS = [0]`, file-level TopN `pred = pred * pred.max(axis=0, keepdims=True)`. Multi-fold V68 "slower" and over the runtime budget. Runtime: not stated.
- **Reported effects (public):** EoS9 baseline 0.950; V68 fold0 W50 TopN1 0.952; fold2 W50 0.950; folds [0,2] W50 0.952; W70/W75 0.950; TopN 0.75/0.50 0.952; V69 EfficientNetV2-S W20 0.952. Final private 0.943, read by the author as a "partially public-aligned" single-fold gain.
- **Did not work:** site/hour/month ecological priors; external teacher correction heads; non-bird specialist heads; per-class blending (rare classes missing positives in folds made class-level AUC unstable); EfficientNetV2-S add-on; stronger V68 weights; multi-fold V68 within runtime.

#### 177 pl (Robust Multispecies Audio Classification for BirdCLEF+2026 Wetland Biodiversity)
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/robust-multispecies-audio-classification-for-birdc (discussion 724837). Writeup: public 0.95288, private 0.94295, "177 / 4094"; matches API (private 177, public rank 108).
- **Front end:** 1-minute ogg resampled to 32 kHz, 12 x 5 s windows; Perch embeddings for one branch, Mel spectrograms for SED (parameters not stated).
- **Models:** Perch temporal branch: Perch logits + 1536-d embeddings; four-layer logit-space priors (global, site, hour, site-hour) with circular Gaussian smoothing on hour priors; per-class MLP probes on PCA embeddings, current and neighbour window scores, per-file mean/max/std, hidden (256,128) for frequent and (128,64) for rare classes; LightProtoSSM (2-layer bidirectional selective SSM, site/hour embeddings, prototype head); ResidualSSM with grid-searched correction weight. SED branch: a single distilled CNN SED (backbone not stated), clip and frame-max logits 50/50.
- **Loss / augmentations / schedule / folds:** not stated.
- **Pseudo-labelling:** none ("does not use large-scale soundscape pseudo-labels").
- **Inference:** ProtoSSM TTA over 6 transformations (0 / ±1 / ±2 window shifts and time reversal). xSED rank blend SED 60% / Perch 40% forms Model_74; then Model_74 96.7%, Model_22 1.2%, Model_51 2.1% (public-notebook members). Five gates: noise suppression (Perch high, SED low), wide-tail temporal continuity, SED signal preservation, sonotype mirroring, rare-class threshold suppression for Amphibia/Mammalia/Reptilia. Taxonomy smoothing genus_alpha=0.15, class_alpha=0.05. ONNX/OpenVINO and runtime: not stated.
- **Reported effects:** no per-technique numbers.
- **Did not work / gaps:** public-private gap attributed to public-LB-driven post-processing tuning and rare-class corrections.

#### 272 chandrasen pandey (BirdCLEF+ 2026 Bronze: EoS, OOF Gating and PCEN Sidecars)
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-bronze-eos-oof-gating-and-pcen-si (discussion 704569). Writeup says "296th of 4243 teams" with selected submission private 0.94141 / public 0.95095; API gives private rank 272, private 0.94221, public rank 319 (0.95095). The 0.94221 equals two candidates the writeup lists (EoS8 + BirdNET + PCEN Sidecar; Ryutoyoda EoS8 Sidecar); rank and score mismatch **UNVERIFIED**.
- **Approach:** no new backbone; a CPU-safe selection workflow over public notebook families (EoS ensembles, PCEN/rank sidecars, BirdNET side information, taxonomy-smoothed variants, Yaroslav replay/taxonomy, prior-axis and rank-fusion variants; NFNet/Aves auxiliaries tried, not champion).
- **Front end / backbones / head / loss / augmentations / schedule / pseudo-labels:** not stated for the final (all inherited from public notebooks).
- **Validation tooling:** grouped-by-recording 5 s soundscape manifest, official-style macro AUC skipping empty classes, weak-tier reports. Local class tiers: 159 zero-positive, 5 one-shot, 15 with 2-5 positives, 6 with 6-10, 49 normally scored. Own-model gate: accept only if macro, focus-class and weak-tier AUC all improve; reject calibration-only post-processing.
- **Submission audit gate:** CPU/offline compatibility, no missing/private artifacts, no blank data-source slots, no timeouts or malformed outputs, frozen champion kept.
- **Candidates (private / public):** EoS+OOF Gated PCEN v9 0.94141 / 0.95095; EoS8 + BirdNET + PCEN Sidecar 0.94221 / 0.95044; Ryutoyoda EoS8 Sidecar 0.94221 / 0.95044; Yaroslav v221 taxonomy 0.94216 / 0.95035; 0950 Replay v9 0.94204 / 0.95030.
- **Inference:** states the 90-minute CPU limit; runtime of final: not stated. Post-processing: rank transforms, power/rank sweeps only with OOF or public evidence, temporal smoothing only when hidden-format safe, taxonomy smoothing only on robust branches.
- **Did not work:** standalone EfficientNet B0/B1 training ("far below" the public family); public notebooks titled 0.952 that scored "around `0.899-0.900`"; missing-artifact notebooks; final-day forks failing with `kernelSessions.get` permission errors; replaying 0.950 controls.

#### 273 Jeki Wan Taufik (Anchor-Based Ensemble with Controlled Sidecar Corrections)
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/anchor-based-ensemble-with-controlled-sidecar-corr (discussion 704778). Writeup public 0.95044 / private 0.94221; API private rank 273 (0.94221), public rank 997.
- **Front end:** not stated, except the optional sidecar uses PCEN preprocessing.
- **Models:** "rank-optimized primary model" (96.95%) built from a prototype-based branch (60%) and SED branch (40%) in rank space; "diversity model" = an additional pretrained audio classifier (3.05%), identity not stated; bird-audio sidecar (identity not stated) as constrained rank-space correction; optional PCEN + ConvNeXt weakly supervised sidecar.
- **Head / loss / augmentations / schedule / pseudo-labels:** not stated.
- **Post-processing parameters:** prior lambda 0.65, file confidence power 0.40, rank-aware power 0.65, delta smoothing alpha 0.20, grid-based correction search; taxonomy smoothing genus 0.15, class 0.05.
- **Sidecar safeguards:** coverage thresholds, top-k agreement, rank overlap checks, mean and group rank-movement budgets, top-3 and top-10 overlap constraints, maximum active correction fraction (values not stated).
- **Inference runtime / ONNX:** not stated.
- **Reported effects:** no numbers; "aggressive ensembling frequently reduced leaderboard performance despite improving local validation scores".

#### 1324 mayakaripel (Efficient Bird Species Detection Using Distilled Sound Event Detection Ensembles)
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/efficient-bird-species-detection-using-distilled-s (discussion 705010). API private 0.94063, public rank 1439 (0.94900). Writeup reports no leaderboard scores. Written as a working-note draft; inference-only on public distilled SED models.
- **Front end:** 32 kHz mono; 5 s windows with 2.5 s hop (50% overlap), n windows = ceil((durationâ5.0)/2.5) + 1; log-mel n_fft 2048, hop 512, 256 mels, power 2.0, top_db 80; ~313 frames per window. fmin/fmax: not stated.
- **Models:** five-fold "publicly available distilled SED models" (backbone not stated), ONNX Runtime, input `(batch, 1, 256, T)`, outputs clip logits `(batch, 234)` and frame logits `(batch, T, 234)`.
- **Head / loss / augmentations / training schedule / pseudo-labels:** none (no training).
- **Inference:** per fold fused = 0.3 x clip + 0.7 x frame-max; mean of sigmoids over 5 folds; EMA temporal smoothing alpha 0.4 (history 0.6); max over overlapping windows covering each submission timestamp; batch size 16.
- **Reported effects:** none; ablation tables (fold correlation, fusion weights 1.0/0.7/0.5/0.3/0.0, EMA 0.4 vs 0.2 vs Gaussian, runtime per stage) are all "To be measured".
- **Limitations listed:** no species thresholds, no temporal graphical model, no geographic priors, mono only, fixed ensemble weights.

#### 1504 Mikhail Karchevskiy (BirdCLEF 2026, A TabPFN-Inspired ICL / Retrieval-Based Pipeline)
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-a-tabpfn-inspired-icl-retrieval (discussion 704392). API private 0.94019, public rank 1544 (0.94726). Writeup states no scores ("Not a top solution").
- **Front end:** Perch 1536-d embeddings; audio parameters not stated.
- **Model:** TabPFN-inspired in-context learner: SwiGLU projection of Perch embeddings to a smaller hidden space, transformer encoder over support tokens (features + labels), learnable thinking tokens, and query tokens (features + dummy label embedding); custom attention mask blocks query-label leakage.
- **Heads:** parametric classifier head plus label-attention retrieval decoder propagating support labels through attention; `final_logits = parametric_logits + gate * label_attention_logits` with a learned gate.
- **Loss / augmentations / schedule / folds / pseudo-labels:** not stated.
- **Inference / ensemble / runtime:** not stated; no SED ensembling or taxonomy/temporal post-processing ("What Was Not Finished").
- **Reported effects:** none. Unfinished items include validation design, metadata tokens (time, coordinates, habitat), gate tuning, branch ablation, rare-class evaluation.

#### 1945 Z & Teacher G (BirdCLEF+ 2026 1935th Place Solution)
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/birdclef-2026-1935th-place-solution (discussion 704986). Title and body say 1935 / 4084; API private rank 1945 (0.93144), public rank 2338 (0.92267); body reports public "around 0.922". Code: https://github.com/zhiyuemouse/BirdCLEF2026-1935th-solution-code
- **Front end:** Perch v2 frozen, 32 kHz mono 5 s (`[160000]`), outputs 14795 class scores, 1536-d embedding, spatial embedding `[16, 4, 1536]`; Perch run as ONNX (TF had compatibility/speed issues). CNN branch log-mel (parameters not stated).
- **Models (final, 5 branches):** Perch context Logistic Regression (mapped 234 scores + embedding + context/file features); Perch spatial Mamba (frequency-mean tokens `[16, 1536]`, LocalMambaBlock x2, pooling, MLP); Perch spatial Attention head on flattened `[64, 1536]` tokens; Perch 60 s sequence SSM over 12 windows with ProtoCLR-style auxiliary loss (best config `protoclr_w005_d192_l2_crossattn`, OOF 0.899790); Stage3 pseudo-trained `convnextv2_atto.fcmae_ft_in1k` CNN with `csiro_conv_v1` style head.
- **CNN training:** stage1 on train_audio with waveform mixup, stage2 on labeled train_soundscapes, stage3 on fold-specific pseudo labels from a Perch + CNN blend teacher. Epochs, LR, optimizer, batch: not stated.
- **Validation:** 66 labeled soundscapes, 739 windows, grouped by filename, OOF macro AUC with empty-class skipping. Teacher folds aligned with CNN folds (5-fold Perch vs 3-fold CNN); strict `pred_by_fold` teacher packages.
- **CV / public LB:** ConvNeXtV2 Atto CNN 0.776060 / 0.843; Perch LogReg 0.867057 / 0.894; Perch MLP 0.878995 / 0.891; spatial Mamba 0.875406 / 0.899; PerchLR + CNN 0.883238 / 0.903; Stage3 CNN alone 0.811590 / 0.839; PerchLR + Stage3 0.905907 / 0.916; 4-branch 0.9283 / 0.920; safe family3 0.937399 / 0.922; retuned 0.938967 / 0.922. Leakage-risk diagnostic 0.945506 (non-strict teacher); strict alternative 0.943794 (not submitted).
- **Inference:** shared Perch ONNX pass; `BLEND_MODE=family3` (label-family logit/rank/file gates), `FILE_SCALE_MODE=topk_mean`, `FILE_SCALE_VALUE=2`; weights PerchLR 0.22625, Mamba 0.14650, Stage3 0.13575, Attention 0.14650, SSM 0.25000. RawWave, Mamba TTA and Stage3 TTA disabled for the 90-minute CPU limit (heavy version timed out). OpenVINO: Stage3 CNN ~4.8x faster locally; Perch ONNX failed to convert.
- **Did not work:** site prior (public "around `0.727`"); MLP or LGBM instead of LogReg; per-class stacking; stage2 CNN mixup/cutmix sweeps; Perch feature mixup; token masking (small local gain only); SSM teacher distillation; RawWave and shifted-window TTAs (too slow).

#### Unranked: tom99763 (101 place Pure Claude-Code Solution (Got Removed from Competition))
URL: https://www.kaggle.com/competitions/birdclef-2026/writeups/101-place-pure-claude-code-solution (discussion 704391). No API rank: the title claims 101st place and says the team "Got Removed from Competition" (**UNVERIFIED**; the team does not appear in the API leaderboard). The body describes the agent workflow; the method itself was promised "in a separate attachment later".
- **Front end:** not stated, except pseudo labels named `sed_20s_rR` (suggesting 20 s SED windows; window length not stated explicitly).
- **Model / backbone:** not stated beyond "2-ckpt" submissions combining backbone/round/fold choices; "PVT R5 fold4 LOCKED" appears in the diversity gate.
- **Training loop (per round):** train 5 folds (early stop = 4), infer all soundscapes, "Residual Corrector" (+0.40 x delta), generate pseudo labels, next round with Perch weight (`perch_w`) decaying: a multi-round Noisy Student with Perch distillation.
- **Loss / augmentations / LR / batch:** not stated.
- **Gates before submission:** L1 soundscape val AUC ≥ 0.9250 plus validity watchdog; L2 Xeno-canto distribution validity on BirdSet XCL (species rank corr ≥ 0.50, coarse JS ≤ 0.10); L3 BirdSet PER soundscape validity (rank corr ≥ 0.45, JS ≤ 0.12); L4 diversity (2-checkpoint per-species correlation median ≤ 0.985); L5 human approval by email via the Gmail MCP. Round validity: 5 folds present, ss_auc in [0.80, 0.99], no NaN, no OOM, no probability collapse.
- **Dry detection:** DRY_PATIENCE 3 rounds with improvement < DRY_EPS 0.001, or best_val_auc stuck near 0.948, or empty backlog, triggers parallel literature-search sub-agents that refill the idea backlog.
- **Inference:** ONNX export FP32 + INT8, 2 checkpoints, `file_level_top_k=1`, 90-minute timeout. Runtime and scores: not stated.
- **Human time:** "about 1-2 hours per week".

#### Unranked: tom99763 ([placeholder] Claude-Code Results for BirdClef2026)
URL: https://www.kaggle.com/competitions/birdclef-2026/discussion/681146 (no writeup). Progress log of the same author's Claude Code workflow, dated 2026-03-13 onward; no final rank.
- **Reported public LB progression (self-reported, UNVERIFIED):** 0.849 best single model (3/15); 0.893 (3/17, distillation added per hengck23's prompt: embed unlabeled soundscapes into a database and distill to PyTorch models); 0.894 (3/18); 0.918 (3/19); 0.921 (3/20); 0.926 (3/22, "53 rounds and 1099 tested methods"); 0.929 (3/25, "secret ingredient" not described); CLAP + Perch approach started 3/30; 0.938 (4/4).
- **Techniques named:** reverse-engineering of a public SED approach to fix CV-LB inconsistency; embedding-database distillation; automatic collection of online ideas; hourly web scraping by a remote agent with local validation loop.
- **Front end, backbone, loss, augmentations, schedule, inference, runtime:** not stated.

#### Unranked: whymelabs (What we learned by NOT beating 0.950, a negative-results map for a small team 🪶)
URL: https://www.kaggle.com/competitions/birdclef-2026/discussion/704405 (no writeup). Claims "289 / 4243 (bronze, public 0.950 / private 0.942)" (**UNVERIFIED**; no attached writeup, not in the API listing). Code: https://github.com/Whyme-Labs/birdclef2026
- **Submitted pipeline:** public lineage: frozen Perch v2 embeddings, Light-ProtoSSM (~60% of blend), distilled 5-fold EfficientNet-B0 SED (~40%), `TAX_SMOOTHING` (0.949 to 0.950). Front-end parameters: not stated.
- **Own experiments and outcomes:** own focal-trained SED LB 0.931 (-0.019); own soundscape Noisy Student SED 0.933 (-0.017); Bird-MAE / AudioMAE linear probe beats public on 0/27 classes; frog/insect specialist beats public on 0/16 rare classes (public SED already 0.991 there); BirdNET, co-occurrence, genus-proxy, iterative smoothing 0.948 to 0.950; diverse 4-arch SED ensemble (EffNetV2-S, ConvNeXt-S, EffNet-B3, SEResNeXt50) 0.954 vs best single 0.933 on one held-out split (+0.021); swapped into the pipeline LB 0.945 (-0.005; members half-trained, weights not re-tuned); added as 7 or 9 SEDs: timeout.
- **Validation:** 13-file clean hold-out excluded from all training including pseudo labels; public SED scored 0.994 there vs 0.950 / 0.942 on hidden test, so absolute hold-out AUC vs baseline is biased; gate on ensemble-vs-best-single and per-class win counts instead.
- **Platform limits:** ~1 MB notebook-size cap (two pipelines = 1.08 MB, rejected) and 90-minute CPU cap ("a single Perch pass nearly fills it; two time out").
- **Loss / augmentations / schedule / batch:** not stated.

#### Unranked: rommelsharma ([0.92+] Solution Approach for BirdCLEF+ 2026)
URL: https://www.kaggle.com/competitions/birdclef-2026/discussion/707874 (no writeup). Reports private macro-AUC 0.92041 (**UNVERIFIED**; posted 2026-06-12, gated on "the late-submission leaderboard"), no rank.
- **Front end:** 128-bin log-mel, 32 kHz, 5 s windows, per-sample z-score normalisation. n_fft, hop, fmin/fmax: not stated.
- **Backbones:** EfficientNet-B0 (Noisy Student JFT-300M then ImageNet-1k) primary; EfficientNetV2-S (ImageNet-21k) ablation members; ECA-NFNet-L0 late member. B0 "beat the larger V2-S in every ablation cell".
- **Head / loss:** GEM frequency pooling forced to fp32 under mixed precision; SED attention head with auxiliary frame-max loss; 234 logits, BCE.
- **Training path:** supervised fine-tuning, Noisy Student self-training on unlabeled soundscapes (largest single jump), Perch v2 knowledge distillation. Extra pseudo-label rounds did not help. Epochs, LR, optimizer, batch, folds: not stated.
- **Deployment:** BatchNorm recalibration on real soundscapes; 6-member ONNX ensemble; probability-space blending beat rank blending; TTA only on cheap members to finish within 90 minutes CPU; fail-loud coverage guardrail after a silently truncated, uniform-filled test tail. Runtime: not stated.
- **Reported effects:** ECA-NFNet-L0 correlation 0.199 vs anchor, added "~+0.011"; byte-identical submissions varied by "~±0.006".
- **Did not work / pitfalls:** fp16 overflow, BatchNorm mismatch, wrong-checkpoint exports; backbone swaps moved the score far less than domain adaptation.

UNVERIFIED items: 9
1. 705281: claim of a "9-hour" CPU kernel budget (Perch pipeline "~7h of the 9h"), contradicting the 90-minute CPU limit.
2. 705281: hardware claims ("1×L20" vs "8 GPUs" and a "16-job fleet").
3. 704609: "within the 9 h kernel budget", contradicting the 90-minute CPU limit.
4. 704834: writeup's final public 0.95036 vs API public 0.95188 for the team.
5. 704569: writeup's "296th of 4243" and selected private 0.94141 vs API rank 272 and private 0.94221.
6. 704391: claimed 101st place and removal from the competition (team absent from the API leaderboard).
7. 681146: self-reported public LB progression 0.849 to 0.938 (no final rank, no writeup).
8. 704405: claimed 289 / 4243 bronze, public 0.950 / private 0.942 (no writeup attached, not in API listing).
9. 707874: claimed private 0.92041 (late submission, no rank).

### Cross-cutting notes for drafters

- Perch v2 is in almost every top-10 system. Embedding distillation into CNN students: 1st (cosine), 3rd, 4th, 5th, 7th (with BirdSet teacher too), 8th (cosine, weight 10). Native Perch as an ensemble member: 1st (0.2 rank blend), 2nd (public Perch notebook), 4th (0.40, rank gating), 6th (public Perch/ProtoSSM). Perch as the fine-tuned backbone itself: 10th. Deliberate non-users: 2nd dropped KD to keep diversity, 9th never used it and calls it a miss; 11th and 12th went without Perch entirely.
- Pseudo-labelling of the unlabelled soundscapes is near universal but the round count varies: 1st 2 (one model 3), 2nd 5 soundscape rounds, 3rd 1, 4th 1 (Perch-distill models only), 5th 1, 6th 2 to 3, 7th 1, 8th 1 (more did not help), 9th about 2, 10th unclear benefit. The 1st place key trick was capping PL label sums so pseudo labels cannot overpower LSS.
- The expert-labelled train soundscapes changed the game: the 1st place built its validation and "injector" around them; 9th trained a class-interaction module only on them; 3rd, 8th and 10th built site / hour priors from them; 3rd tuned batch shares of labelled windows (0.05 to 0.1).
- Reuse of the 2025 2nd place XC-pretrained EfficientNetV2-S (Sydorskyy / vialactea): 2nd, 3rd, 4th, 5th, 6th, 9th. The 1st place reused its own 2025 Noisy Student recipe and extra-data set; 2nd reused that set for its Insecta specialist.
- Taxon-aware handling: Insecta / Amphibia specialists (1st, 2nd), genus-level model (1st), sonotype mirroring (2nd, 4th, 8th), sonotype-specific stackers (8th), per-taxon smoothing (1st kernel by class, 9th, 10th), amphibian month prior (10th). The overview ranks Insecta lowest (0.785 class mean) and credits the 1st place specialist.
- CPU export: OpenVINO at 3rd, 4th (one model), 6th (one fused graph with shared log-mel), 8th, 10th; ONNX Runtime for Perch at 4th. Blending in rank space instead of probability space: 1st, 4th, 6th, 7th.
- Window length: 5 s won at 1st, 2nd, 3rd, 6th, 8th; 10 s at 7th and 9th; 20 s at 10th and 11th. Several teams (1st, 2nd, 6th) report longer windows failing.
- Coding agents were openly used: Claude Code at 1st, 2nd, 6th; Codex at 8th; GPT for the 10th place Perch port. The 1st and 6th place both say ideas came from the human and implementation from the agent; a fully autonomous Claude Code entry (topic 704391) was removed from the competition, and the 96th place used a Claude Code harness.

### UNVERIFIED items in this section: 7

- Private rank 289 for the negative-results topic 704405 is self-reported and not in the API extract.
- The reason the tom99763 team (topic 704391) was removed is not stated in any source read.
- Content of team working notes on CEUR-WS (other than the overview PDF) was not opened; descriptions rely on the overview's summaries and titles.
- CEUR paper numbers for the Whyme Labs and Etheredge (GREBE) notes cited by the overview were not seen in the volume index text read (last ~4k characters of the index page not read).
- URL of the Springer "Overview of LifeCLEF 2026" umbrella paper was not fetched.
- Rank 18 block: the writeup reports its 3-model submission at 0.957 private, but the API final private is 0.95463, which matches the 4-model row (0.955); which run was selected is not stated.
- Rank 23 block: the writeup states private 0.956 for the ensemble with seresnet, while the API final private is 0.95358; not reconciled.

