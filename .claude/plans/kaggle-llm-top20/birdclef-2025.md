# BirdCLEF+ 2025: top-20 and writeup enumeration

- Slug: `birdclef-2025` (competition id 91844, forum id 6845874); 2,031 teams (API, after leaderboard cleaning).
- Existing deep coverage: `.claude/plans/kaggle-audio-writeup-bank-part3c.md`, H2 `## BirdCLEF+ 2025 (birdclef-2025)` (facts, decision logs 1 to 3, technique blocks for all 23 sources, CLEF working notes). This file does not repeat that detail.
- Leaderboard pulled from `competitions.LeaderboardService/GetLeaderboard` on 2026-12-08. Public/private split 34%/66%.
- 23 writeups found: 18 attached Kaggle writeups, the 8th place discussion post (583324), and 4 CEUR-WS Vol-4038 working notes (paper_256 is the 2nd place team; paper_249, 254, 259 are low-ranked or unranked teams).

## Top-20 table

| Priv rank | Team | Members (Kaggle usernames) | Private | Public rank | Writeup | Approach (one line) |
|---|---|---|---|---|---|---|
| 1 | Nikita Babych | nikitababich | 0.93067 | 1 | nikita-babych-1st-place-solution-multi-iterative-n | 20 s SED, 4 rounds noisy-student self-training (0.5/0.5 mix with pseudo-labelled soundscape), power-sharpened labels |
| 2 | volodymyr vialactea | vialactea, vladimirsydor | 0.92893 | 6 | volodymyr-vialactea-2nd-place-journey-down-the-rab + CEUR paper_256 | XC-pretrained backbones, filtered soft pseudo-labels in 2 to 3 iterations, file-max postprocessing |
| 3 | Leon&Simon | leonshangguan, shanzhong8 | 0.92801 | 5 | leon-simon-3rd-place-solution | CNN + SED, 5 backbones, 102 BirdCLEF 2023 classes as validation, voice-cleaned CSA, ONNX |
| 4 | Dylan Liu | dylanliuofficial | 0.92449 | 11 | dylan-liu-4th-place-solution | Soft pairwise AUC loss + semi-supervised, 16 EfficientNet-family SED models |
| 5 | Noir | zuoliao11, myso1987, yuukiyuno | 0.92427 | 2 | noir-5th-place-solution-self-distillation-is-all-y | Born-again self-distillation 4 to 5 rounds, then soundscapes 1:1 |
| 6 | Takoi | takoihiraokazu | 0.92353 | 3 | takoi-6th-place-solution | SED, BCE on clipwise and max segment logits, PL from max segment logits |
| 7 | yokuyama & RihanPiggy | yokuyama, honglihang | 0.92278 | 7 | yokuyama-rihanpiggy-7th-place-solution | Species-subset expert models, 4 PL iterations, per-soundscape max postprocessing |
| 8 | Starry | shtljw | 0.92242 | 8 | discussion 583324 (no attached writeup) | PL + MLD KD + FilterAugment + online PL, 2 SED + 1 CNN |
| 9 | finally not overfitting | yuanzhezhou, i2nfinit3y | 0.92163 | 18 | finally-not-overfitting-9th-place-solution | 2023 2nd place SED code, top-10% soft PL, ONNX (timeout cost a better ensemble) |
| 10 | lhwcv | lihaoweicvch | 0.92137 | 16 | lhwcv-10th-solution | SED + CE with negative-logit penalty, two-threshold PL |
| 11 | Baiph | pingfan | 0.91986 | 14 | baiph-11th-solution | 316 classes, CE over BCE, entropy-screened PL |
| 12 | 223223223 | yuyagi, zone0906 | 0.91863 | 25 | 223223223-12th-place-solution | Frequency-attention SED, checkpoint soup, EMA, OpenVINO |
| 13 | H&K&Z | itsuki9180, leehann, gentlezdh, kekshibata | 0.91858 | 12 | h-k-z-13rd-solution-for-birdclef-2025 | 2023 2nd place SED code, voice removal, Sumix |
| 14 | Kelvin & Yevhenii | xyzdivergence, evgeniimaslov2 | 0.91848 | 19 | kelvin-yevhenii-14th-place-solution | Single v2_m SED, KD mixing full-audio and chunk labels |
| 15 | Wonder of U | takanashihumbert | 0.91787 | 9 | no writeup found | - |
| 16 | sqrt4kaido | nomorevotch | 0.91546 | 15 | no writeup found | - |
| 17 | Hicham Bellafkir | hichambellafkir | 0.91503 | 4 | no writeup found | - |
| 18 | Beelzebul | xuanmingzhang777 | 0.91473 | 24 | no writeup found | - |
| 19 | coolz | cooolz | 0.91426 | 17 | no writeup found | - |
| 20 | hamlet | ghosthamlet | 0.91402 | 26 | no writeup found | - |

Writeups outside the top 20 (all covered in the post): 26 Salman Ahmed, 28 We are birds, 29 Toads & Locust, 38 Hatol, 147 C R Suthikshn Kumar; CEUR paper_249 (DS@GT), paper_254 (team echo), paper_259 (Tan & Wang, self-reported 1455th).
