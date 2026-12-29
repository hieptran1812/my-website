---
title: "OpenAI to Z on Kaggle: how five winners hunted Amazon sites with lidar, satellites and LLMs"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "OpenAI's 400,000 USD Kaggle hackathon asked 225 teams to find possible archaeological sites under the Amazon canopy with open data and OpenAI models. All five winners, taken apart: what data they used, what they trained, what their public code and data really show, and why borrowed labels beat language models."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "hackathon", "geospatial", "lidar", "remote-sensing", "archaeology", "computer-vision", "reproducibility"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 44
---

> **TL;DR.** The OpenAI to Z Challenge (Kaggle, 15 May to 29 June 2025) asked teams to use open data and OpenAI models to find **possibly hidden archaeological sites in the Amazon**, with a focus on Brazil. 225 teams entered; an expert panel picked five winners, and 1st to 3rd took 250k, 100k and 50k USD. **The decisive lever was labelled data, not the language model:** the top three each trained a classical detector on labels borrowed from published site catalogues, a canopy-error trick, or a Maya lidar dataset, and could show a number that checked it. 4th and 5th presented platforms built around LLM reasoning, with no labelled evaluation. Reading the public code changes the picture further: about two thirds of the winner's 66 paired candidates are what luck in the same region would produce, and 5th place's exported sites are typed-in constants. **The one lesson:** when domain experts judge, the evidence chain wins; the LLM belongs at the end, explaining what a trained model and an independent signal already agree on. Every site in this post is **the team's own claim, not verified on the ground**.

![The OpenAI to Z Challenge on one card: six and a half weeks, 225 teams, a two-source gate, prize bars to scale, and the lever strip with Data lit](/imgs/blogs/kaggle-openai-to-z-challenge-winners-1.webp)

There is no leaderboard and no hidden test: nobody knows where the undiscovered sites are. That single fact is why the winning entries look less like LLM demos and more like careful remote-sensing papers.

Every candidate site, confidence score and validation number below is **the team's own claim**. No winner reports a field visit, and I found no source saying any candidate has since been verified. For this version I read the public repos, notebooks, logs and exports as well as the writeups. Where artifacts contradict a writeup, or have vanished (the 3rd-place repo returns 404), I say so. A few of the overview figures keep the winner's published counts (4,067 and 67); section 6 explains why the repo's 4,607 and 66 are the right ones. The figures are illustrative redraws, not copies of any team's imagery.

**225 writeups found, all covered.** Every one of the 225 teams published a Kaggle Writeup. The five prize winners get a full section each (sections 6 to 10); the other 220 are grouped by theme with counts, representative examples and a link to the writeups tab in section 11.

New to the series? [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work) covers judged hackathons; the closest sibling is OpenAI's other 2025 hackathon, the [gpt-oss red-teaming challenge](/blog/machine-learning/learn-from-kaggle/kaggle-gpt-oss-red-teaming-challenge-findings).

## 1. The brief in 60 seconds

As a friend would put it: "OpenAI put up 400,000 dollars in cash and credits for anyone who could point at a spot in the Amazon rainforest and convince archaeologists that something human-made is hiding under the trees, using only free data and OpenAI's models."

Formally, from the Overview, Prizes and metadata pages:

| Item | Value |
| --- | --- |
| Dates | 2025-05-15 to 2025-06-29 (about six and a half weeks) |
| Task | Find possibly hidden archaeological sites in the Amazon biome, focus on Brazil |
| Data | Competitors find their own: lidar tiles, Sentinel imagery, colonial diaries, papers |
| Model requirement | "Your quest must be supported using OpenAI models to be eligible" (o3, o4-mini, GPT-4.1 named) |
| Checkpoint advice | Host PDF includes "predict and verify the lat/long with two independent methods" |
| Entrants | 225 teams, 309 competitors, 225 submissions |
| Prizes | 1st 250,000 USD, 2nd 100,000 USD, 3rd 50,000 USD, each half cash and half OpenAI credits; 4th and 5th "kudos" |

One arithmetic note: the metadata field says 500,000 USD, but the rules add up to 200,000 USD in cash plus 205,000 USD in credits. That is the three main prizes (400,000 USD, split 50/50) plus five early-sharing awards of 1,000 USD in credits. Treat 500,000 as a stale field.

There is **no notebook budget**, no GPU limit and no hidden test. The constraint was not hardware, it was belief: a panel of archaeologists had to be persuaded.

## 2. The judging rubric

![The rubric to scale: a pass/fail gate on public sources, then five equal 20-point criteria, and the funnel from 225 teams to 5 finalists judged live](/imgs/blogs/kaggle-openai-to-z-challenge-winners-2.webp)

The rubric has two stages, and the figure draws both. First a **pass/fail gate**: at least two verifiable public sources (a lidar tile ID, a DOI, a satellite scene ID), links that open without a paywall, and no plagiarism. Fail it and nothing else is read. Then five criteria at **20 points each**:

$$
S \;=\; \mathbb{1}[\text{gate passed}] \cdot \sum_{k=1}^{5} s_k, \qquad 0 \le s_k \le 20, \qquad S_{\max} = 100
$$

where $s_k$ is the score on criterion $k$ and the indicator zeroes the total when the gate fails. In plain words:

| Criterion | What it rewards | Weak entry |
| --- | --- | --- |
| Evidence depth | Independent signals converging on one point | One image and a story |
| Clarity | Overlays and measurements a reader can follow | A wall of model output |
| Reproducibility | A stranger can rerun it from public IDs | "See the attached report" |
| Novelty | A method or source others did not use | The default NDVI notebook |
| Presentation craft | Includes answering judges live | A slick video, no method |

The rules said the **top five would be judged in a livestream** by subject-matter experts, OpenAI staff and a "mystery AI leader". I found only a six-minute edited [finalist video](https://www.youtube.com/watch?v=0Ka-Je6mIs8), not a full public stream. The named judges were archaeologists Sarah Parcak and Chris Fisher, plus Philip Bogdanov of OpenAI. The winners post (602618) has the archaeologist panel weighing "potential archaeological impact, investigative ingenuity, depth and creativity of insights, and reproducibility (the ease with which experts can retrace and verify every step of evidence)".

There are **no per-winner rubric scores**. The winners post names only the 1st-place team, and the only judge comments I found, in National Geographic, are also about 1st place. Everything below about *why* an entry placed where it did is my inference, labelled as such.

Read the rubric with an engineer's eye: three of the five criteria (evidence depth, clarity, reproducibility) are about the **audit trail**, not the discovery. That is the right incentive when nobody can check the answer, and it is the key to the results.

## 3. What made it hard: the canopy, the pixel size, and no ground truth

![An illustrative cross-section of one buried ditch: optical sees only canopy, a 30 m DEM averages the ditch away, a 1 m lidar terrain model traces it](/imgs/blogs/kaggle-openai-to-z-challenge-winners-13.webp)

Three problems stack on top of each other, and every winner is a different answer to the same three.

**The canopy.** The Amazon's pre-Columbian earthworks (ring ditches, mounds, geometric enclosures called geoglyphs) sit under closed forest. Sentinel-2 sees the top of the trees; its 10 m pixels can catch a vegetation difference over buried soil, not the earthwork. Radar-derived global elevation models such as SRTM or NASADEM read somewhere inside the canopy, so their "terrain" carries a bias of tree height.

**The pixel size.** Global elevation models come at 30 m, and the 3rd-place writeup argues that structures smaller than 30 m vanish in that grid. Airborne lidar fixes this: some laser pulses slip through gaps in the leaves, and the last returns are gridded into a **digital terrain model** (DTM) at about 1 m. The catch is coverage: it exists only where someone flew it.

**No ground truth.** In a normal competition a hidden label file decides who is right. Here, the honest label for every unexplored square kilometre is "unknown", and a model's output in new forest can only be checked by another signal or a person walking there. The host's advice, "predict and verify the lat/long with two independent methods", is the workaround: if two methods with different failure modes agree, coincidence is less likely.

So the real contest was **how to manufacture evidence without labels**. Three answers won: borrow labels from published catalogues (1st), turn an instrument's error into signal (2nd), borrow labels from another rainforest (3rd).

## 4. The winners table: all five

Five winners, places from the tracks API, all with a Kaggle Writeup: this post covers 5 of 5 in depth, and the 220 non-winning writeups in section 11.

| Place | Team | Core method | Region | Source |
| --- | --- | --- | --- | --- |
| 1st, 250k USD | Black Bean (Yao, tianmiao11, Yingjie Zhang) | Two ResNet-18s (elevation, optical) on 4,607 known sites, cross-modal pairing, 66 candidates | Whole biome | [writeup](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/amazon-archeological-site-discovery-a-deep-learnin) |
| 2nd, 100k USD | Commencis (Dorukhan Arslan, Ece Ünal, Pınar Ersoy, Ebubekir), GlyphTrack | GEDI-vs-DEM residual plus PU LightGBM, o3 triage, 4 candidates | Acre, Brazil | [writeup](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/glyphtrack-detection-of-anomalies-under-canopy) |
| 3rd, 50k USD | mxsx (Maja Somrak) | Segmentation trained on Maya lidar, fine-tuned on Tapajós, run on 1 m lidar | Brazilian lidar tiles | [writeup](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/amazonian-archaeology-discovery) |
| 4th, no cash listed | CloudJas, Archaios | Azure platform: classical lidar processing, four-agent LLM "team", RAG | User-supplied | [writeup](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/archaios-explore-hidden-world-with-open-ai) |
| 5th, no cash listed | GnosisPoet, TerraReveal | CNN, XGBoost, GPT-4.1, o3 claimed; 12 anomalies claimed, 5 exported | Peru | [writeup](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/terrareveal) |

Only 1st place searched the whole biome, and 5th worked in Peru despite the Brazil focus.

## 5. The landscape: a feature matrix across all five winners

![Feature matrix across the five winners: data, method and evidence features, filled where the writeup shows it, with an N of 5 count per row](/imgs/blogs/kaggle-openai-to-z-challenge-winners-4.webp)

Counting only cells the writeups support (TerraReveal's "claimed" cells are drawn but not counted). The matrix was drawn from the writeups; sections 6 to 10 go further and check the code:

- **3 of 5 trained their own detector on their own labelled dataset**, and those three are exactly places 1 to 3.
- **2 of 5 report any quantitative evaluation** (Black Bean's validation accuracy, GlyphTrack's AUC and AP). The 3rd place's numbers sat in the repo that now 404s, so that cell is "?".
- **2 of 5 writeups state a candidate count** (67 and 12; the repo and the export hold 66 and 5). GlyphTrack's notebook adds a third, with 4. **0 of 5 report field or independent ground-truth validation.**
- **1 of 5 used historical texts** (Archaios), although the brief explicitly invited colonial diaries.

### Table stakes

Every winner cleared the gate with named public datasets, presented results on a map, and, with one exception, kept the OpenAI model **outside the core detector**: describing, triaging or interpreting. The exception is Archaios, where a vision model reads relief images made by a classical pipeline.

### What separated 1st to 3rd from 4th and 5th

My inference: the top three each **trained on real labels**, and the top two showed a number that checked the model. The bottom two built **platforms** where GPT and o-series models reason over imagery, with no labelled evaluation. With three of five criteria rewarding the audit trail, that ordering is what you would predict.

### Where the winners contradict each other

| Question | One side | Other side |
| --- | --- | --- |
| Is airborne lidar essential? | mxsx: yes, a 30 m grid cannot see features under 30 m | GlyphTrack: use GEDI and DEM error instead; Black Bean won with 30 m NASADEM |
| How big a search area? | Black Bean: the whole biome | GlyphTrack: Acre; TerraReveal: one Peruvian box; Archaios: whatever is uploaded |
| How much LLM? | Black Bean: a describer, after selection | Archaios: a four-agent expert panel with RAG |

The describer won: that is the headline of this hackathon.

## 6. 1st place: Black Bean, a basin-wide supervised search

![Black Bean as a map: overlapping 2 km windows, elevation and optical hits, known-site exclusion circles, and pairs within 2 km becoming candidates](/imgs/blogs/kaggle-openai-to-z-challenge-winners-5.webp)

### The intuition

If you cannot label the unknown forest, label the known one. Archaeologists have published thousands of Amazonian site locations. Treat each as a positive, sample random forest far from all of them as negatives, train a classifier, and slide it across the basin. Wherever it fires and nothing has been reported is a candidate.

The trap is that such a classifier also learns "looks like where archaeologists happened to survey": near rivers, roads, clearings. Black Bean's answer is a second model that sees different physics, and a rule that keeps only places where both agree.

This is also the best-documented winner. The [repo](https://github.com/tianmiao11/amazon-archaeology-explorer/) ships the training scripts, every elevation patch, both trained checkpoints and the intermediate cluster lists, so the pipeline can be audited stage by stage. The counts and settings below come from commit `6819a9d`.

### The funnel, counted from the repo

![Black Bean's funnel as shipped in the repo: 9,214 labelled patches, 8,114 heatmap clusters, 66 pairs within 2 km, 3 showcased sites](/imgs/blogs/kaggle-openai-to-z-challenge-winners-16.webp)

**Labels.** The writeup says 4,067 positives, but that is a typo: its own Table 1 sums to **4,607**, and the repo holds 4,607 positive and 4,607 negative patches.

| Catalogue | Positives |
| --- | --- |
| [PeerJ 2023, machine-learning site prediction](https://peerj.com/articles/15137) | 1,811 |
| [Science 2023, "more than 10,000 earthworks"](https://www.science.org/doi/10.1126/science.ade2541) | 1,181 |
| [jqjacobs geoglyph list](https://jqjacobs.net/archaeology/geoglyph.html) | 1,118 |
| [Peruvian Amazon sites](https://www.nature.com/articles/s41597-021-01067-7) | 307 |
| [Casarabe urbanism, Bolivia](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9177426) | 149 |
| [Mound villages, Acre](https://journal.caa-international.org/articles/10.5334/jcaa.45) | 41 |
| **Total** | **4,607** |

Negatives are random points inside the biome, stratified by grid cell and at least 2 km from any positive.

**Two inputs, two models.** Elevation is NASADEM at 30 m, cut into 64x64 patches (about 1.9 km). The writeup calls it lidar; it is a radar-derived model, which is why it carries canopy bias. Four derived layers (Gaussian smoothing, slope, Laplacian, local standard deviation) bring it to five bands. Optical is Sentinel-2 bands B2, B3, B4 and B8 at 10 m, 206x206 pixels, from the least cloudy 2024 scene. Each input gets its own ResNet-18. (If ResNets are new to you, [why convolution works](/blog/machine-learning/computer-vision/why-convolution-works) is the background.)

**Scan, cluster, pair.** A 2 km window slides with a stride of about 1 km. High-probability pixels are grouped with DBSCAN, leaving 5,875 elevation clusters and 2,239 optical ones. An elevation hit and an optical hit within 2 km of each other become one candidate, plotted at the midpoint. That leaves **66** on the explorer and in the CSV (the writeup says 67). The team inspected each by eye and showcased three.

**Where OpenAI sat.** The explorer shows a "GPT-4o Archaeological Site Interpretation" per candidate, 433 to 670 words in a fixed five-part template. No prompt or API code is in the repo, and no OpenAI model touches detection, scoring or filtering.

### The model, line by line

From [`train_dem_resnet.py`](https://github.com/tianmiao11/amazon-archaeology-explorer/blob/6819a9d0b4da8db1f5c723761e580b744f95b83a/00_code/train/train_dem_resnet.py#L72-L119) (repo licence CC0):

```python
class ResNet5Band(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.resnet18(pretrained=False)
        base.conv1 = nn.Conv2d(5, 64, kernel_size=3, stride=1, padding=1, bias=False)
        base.maxpool = nn.Identity()  # Remove maxpool to preserve spatial resolution
        base.fc = nn.Sequential(
            nn.BatchNorm1d(base.fc.in_features),
            nn.Dropout(0.4),
            nn.Linear(base.fc.in_features, 2)
        )
        self.model = base
...
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
```

- **`pretrained=False`.** ImageNet weights expect three colour bands. With five terrain bands and about 9,200 patches, the team trains from scratch.
- **`conv1` with a 3x3 kernel and stride 1, and `maxpool` removed.** This is the important edit. The stock stem shrinks an image fourfold before the first residual block; a 64-pixel patch would become 16x16 at once. A 200 m earthwork is only about 7 pixels wide at 30 m, so early downsampling would erase it. Without the stem, the first block still sees 64x64.
- **`BatchNorm1d`, `Dropout(0.4)`, `label_smoothing=0.1`, weight decay.** Four regularisers for a small, noisy label set. Label smoothing stops the model from being fully certain about any one patch, sensible when some catalogue coordinates are rounded to two decimals (about 1.1 km).

| Setting | Elevation model | Optical model |
| --- | --- | --- |
| Input | 5 bands, 64x64 | 4 bands, about 206x204 |
| Stem | 3x3, stride 1, no maxpool | Stock 7x7 stem |
| Optimiser | AdamW, 1e-3 | Adam, 1e-3 |
| Schedule | Cosine, 50 epochs | ReduceLROnPlateau, 25 epochs |
| Batch size | 32 | 64 |
| Split | 70/15/15, stratified | 80/20, random, no seed |

GPU type, training time and the cost of exporting about 700 GB of imagery (the README's figure) are not published.

### The evidence the team reported

There is no ablation table. What exists:

- **Separate versus mixed models.** One ResNet on both inputs lost to two separate ones "after trial on a smaller batch of data". No numbers.
- **ResNet-18 versus others.** It "showed an advantage over the others", which are not named.
- **Accuracy.** "More than 70%" on validation in the writeup, about 75% in the README. The elevation script also prints a held-out test accuracy, but no value is published.
- **Pairing radius.** The repo ships fused lists at three radii, and the writeup never discusses them. This is the closest thing to a real ablation, so I analysed it.

### Is pairing better than luck?

![Black Bean's pairing radius sweep: shipped pairs at 1, 2 and 5 km against two chance baselines, uniform scatter and same-region scatter](/imgs/blogs/kaggle-openai-to-z-challenge-winners-15.webp)

Pairing is the decisive step: it turns 8,114 clusters into 66 candidates. The logic is that two models with different failure modes rarely fail in the same place. But with thousands of points per modality, some pairs will land within 2 km by accident. How many?

The shipped cluster files let us measure it. The test below uses two baselines. **Uniform luck** scatters both sets evenly over the biome. **Same-region luck** is stricter: it keeps every optical cluster in place and moves each elevation cluster 10 to 20 km in a random direction. That preserves "both models like this part of the basin" and destroys "both models like this exact spot".

```python
# How many DEM-S2 pairs would luck produce? Uses the two cluster CSVs that
# Black Bean ships in 03_inference/cluster/. Our analysis, not the team's.
import csv, math, random
random.seed(0)
KM = 111.195                                   # km per degree of latitude

def load(path):
    return [(float(r["lat"]), float(r["lon"]))
            for r in csv.DictReader(open(path, encoding="utf-8-sig"))]

def paired(dem, s2, radii, c=0.1):             # DEM clusters with an S2 hit in range
    grid = {}
    for p in s2:
        grid.setdefault((int(p[0] // c), int(p[1] // c)), []).append(p)
    out = [0] * len(radii)
    for a, b in dem:
        i, j = int(a // c), int(b // c)
        near = min((KM * math.hypot(a - p, (b - q) * math.cos(math.radians(a)))
                    for x in (-1, 0, 1) for y in (-1, 0, 1)
                    for p, q in grid.get((i + x, j + y), ())), default=1e9)
        out = [n + (near <= r) for n, r in zip(out, radii)]
    return out

def shift(points, lo=10, hi=20):               # move each point 10 to 20 km at random
    moved = []
    for a, b in points:
        t, d = random.uniform(0, 2 * math.pi), random.uniform(lo, hi)
        moved.append((a + d * math.sin(t) / KM,
                      b + d * math.cos(t) / (KM * math.cos(math.radians(a)))))
    return moved

dem, s2 = load("cluster_nasadem.csv"), load("cluster_sentinel2.csv")
radii, area = (1, 2, 5), 6.7e6                 # biome area in km^2, approximate
real = paired(dem, s2, radii)
runs = [paired(shift(dem), s2, radii) for _ in range(50)]
for k, r in enumerate(radii):
    flat = len(dem) * len(s2) * math.pi * r * r / area
    local = sum(x[k] for x in runs) / len(runs)
    print(f"r={r} km  real {real[k]:3d}  uniform luck {flat:5.1f}  same-region luck {local:5.1f}")
at2 = sorted(x[1] for x in runs)
print(f"2 km, 50 shuffles: min {at2[0]}, max {at2[-1]}; {sum(v >= real[1] for v in at2)} reach the real count")
```

```console
r=1 km  real  15  uniform luck   6.2  same-region luck  11.6
r=2 km  real  65  uniform luck  24.7  same-region luck  44.1
r=5 km  real 358  uniform luck 154.2  same-region luck 272.6
2 km, 50 shuffles: min 20, max 64; 0 reach the real count
```

(My distance approximation finds 65 of the 66 shipped pairs at 2 km; one sits right at the limit.) Two readings, both true:

- **The agreement is real.** None of 50 shuffles reaches the true count, so the two models do share site-level signal.
- **It is weak.** Same-region luck alone gives about 44 pairs, two thirds of the list. Only around a third of the pairs are explained by the models agreeing on an exact spot. A chance pair could still be a real site, but its "two independent methods" support is thinner than it looks.

The counts also grow with the search area: 1 to 2 km multiplies pairs by 4.4, where pure area growth gives 4. A sharp signal would saturate at small radii instead. The fix is cheap: run this null test, then choose the radius with the largest excess over luck, and tell the judges the excess.

### Where the validation number is soft

The six catalogues overlap, and they were concatenated without deduplication. By my count on the shipped metadata, 35% of positives have another positive within 100 m. Simulating the script's 70/15/15 random split, about 24% of validation positives have a near-identical training patch within 100 m. The model can recognise part of its validation set, so "above 70%" is probably optimistic for unseen forest. Deduplicating first and splitting by region would give the honest number.

The clustering step is also gentler than it sounds. DBSCAN with `min_samples = 3` suggests that three detections must agree. But it runs on heatmap *pixels*, and one stride block covers 32x32 = 1,024 of them. The smallest shipped cluster has exactly 1,024 points: a single block is enough, so lone hits are never treated as noise.

### Where writeup and repo differ

| Item | Writeup | Repo |
| --- | --- | --- |
| Threshold | Above 0.8 | Elevation clusters start at 0.90, optical at 0.80 |
| Cluster location | Mean of coordinates | Highest-probability pixel |
| Smoothing sigma | 10 | 1.0 in the training script |
| Pairing radius | 2 km | Script uses 1 km; the 2 km list comes from unshipped code |
| Extra filter | Not mentioned | A script removes points within 2 km of rivers |
| Elevation inference | Five bands | Script builds four bands and cannot load the shipped checkpoint |

None of this looks like concealment; it is what a repo looks like when several versions (the checkpoint was saved as `best_model_7`) are uploaded in the last two days. But an exact rerun needs detective work, even here.

### What the judges and the team said

[National Geographic](https://www.nationalgeographic.com/science/article/amazon-openai-competition-archaeology-machine-learning-artificial-intelligence) has the only judge commentary I found on any winner. It says the judges liked an approach that was easy to replicate and that merged public datasets creatively. Archaeologist Sarah Parcak: "The process ended up closely mirroring the one that remote sensing people do." The team told the magazine it had no current plans to visit the sites.

The writeup is candid about limits. The labels were "not supervised by team members" for lack of archaeological knowledge. Modern activity at documented sites may mislead the optical model. Soil and climate bands are named as the next step.

**Assessment.** The gain comes from the framing, not the network: 4,607 borrowed labels turn an unanswerable question into image classification, and any modern backbone would do a similar job. It beat 2nd place, in my reading, on scope and legibility: the whole basin, a short list, a page per site, and the host's two-methods advice taken literally. The fragile part is the pairing evidence, which nobody quantified. The transferable lesson is to borrow labels, demand agreement between sensors, and always report how much agreement luck would give you.

## 7. 2nd place: GlyphTrack, turning instrument error into signal

![An illustrative transect: GEDI ground returns under a canopy-biased DEM, the estimated 20 m bias removed, and residual bumps and hollows beyond 2 m flagged as micro-relief anomalies](/imgs/blogs/kaggle-openai-to-z-challenge-winners-6.webp)

### The intuition

Commencis started from a constraint: airborne lidar "can't be an available solution sometimes, as we experienced". What free, global data reaches the ground at all? **GEDI**, a lidar on the International Space Station that measures ground height at sparse footprints. Compare GEDI's ground with a global elevation model and the difference is mostly canopy bias. Model the bias, subtract it, and the residual should be near zero. Where it is not, something on the ground is higher or lower than predicted: a mound or a ditch.

The writeup is about 400 words. The method lives in the [public notebook](https://www.kaggle.com/code/ceeluna/glyphtrack-detection-of-anomalies-under-canopy), 76 cells that ran in roughly 43 minutes on a Kaggle CPU. Everything below comes from its code and run log.

### Stage 1: micro-relief from GEDI

1. **Residual.** For each sample, take the elevation-model height stored inside the GEDI product (TanDEM-X, per the code comment) minus GEDI's ground return.
2. **Bias model.** A Huber regression inside RANSAC predicts that difference from two features, canopy height (`rh98`) and tree cover. Both parts resist outliers, so a mound cannot drag the fit towards itself.
3. **Score.** The leftover becomes a robust z-score, then **Pglyph**, the plain average of three terms between 0 and 1:

$$
P_{\text{glyph}} = \tfrac{1}{3}\left[\min\!\left(\tfrac{|z|}{z_{95}},\,1\right) + \max\!\left(0,\,1-\tfrac{\text{slope}}{s_{90}}\right) + \max\!\left(0,\,1-\tfrac{\text{TRI}}{t_{90}}\right)\right]
$$

Here $z$ is the residual anomaly, TRI is a terrain ruggedness index, and $z_{95}$, $s_{90}$, $t_{90}$ are the 95th and 90th percentiles within the area. In words: a big height surprise on flat, smooth ground scores high, because natural bumps usually come with rough terrain. Points whose Pglyph is an outlier (robust z above 2.5) become candidates.

The residual step as a toy, on the illustrative numbers in the figure (**not the team's code or data**):

```python
# Illustrative toy of the GlyphTrack idea. NOT the team's code or data.
# A DEM over forest reads high by the canopy; GEDI gives true ground heights
# at sparse footprints. Fit the bias, keep the residual, flag big ones.
gedi = [200, 201, 203, 202, 204, 209, 203, 198, 204, 205, 206, 205, 207]
dem  = [220, 221.5, 222.5, 222.3, 223.8, 224.5, 223, 221.8, 223.7, 225.2, 225.6, 225.1, 226.8]
x    = [250 * i for i in range(len(gedi))]

diffs = sorted(d - g for d, g in zip(dem, gedi))
bias = diffs[len(diffs) // 2]            # median: a robust one-number "regression"
for xi, d, g in zip(x, dem, gedi):
    r = g - (d - bias)                   # ground minus bias-corrected DEM
    flag = "bump" if r > 2 else "hollow" if r < -2 else ""
    if flag:
        print(f"x={xi:5d} m  residual={r:+.1f} m  {flag}")
print(f"canopy bias estimate: {bias} m")
```

```console
x= 1250 m  residual=+4.5 m  bump
x= 1750 m  residual=-3.8 m  hollow
canopy bias estimate: 20 m
```

The two anomalies barely move the median. A least-squares fit would let a big mound raise the bias estimate and partly hide itself.

**The evidence for this stage is one tile.** On a 1 km lidar tile near Rio Branco with a known geoglyph, the team shows its top point landing on the earthwork. There is no hit rate over the thousands of known sites. And because the cut-offs are percentiles of the same area, the method always ranks something highest, geoglyph or not.

### Stage 2: which district to look in

A LightGBM ensemble scores 3 km tiles over a rectangle around Acre on **four features**: elevation, soil phosphorus (people enrich soil), and distance to the nearest and second-nearest river reach. The model is **Positive-Unlabelled bagging**, from notebook cell 42:

```python
for i in range(self.n_estimators):
    rs = rng.randint(0, 2**32 - 1)
    unl_idx = rng.choice(len(X_unl),
                         size=int(self.u_frac * len(X_unl)),
                         replace=False)
    X_bag = pd.concat([X_pos, X_unl.iloc[unl_idx]], ignore_index=True)
    y_bag = np.concatenate([np.ones(len(X_pos), dtype=int),
                            np.zeros(len(unl_idx), dtype=int)])
    est = clone(self.base_estimator)
    est.set_params(random_state=rs)
    est.fit(X_bag, y_bag)
    self.estimators_.append(est)
```

- **Every bag keeps all positives.** Known sites are scarce and trusted.
- **Every bag draws a different 60% of the unlabelled points** (`u_frac = 0.6`) and calls them zeros. Some of those zeros are undiscovered sites.
- **Averaging 30 bags dilutes the damage.** A hidden site is a "zero" in some bags and absent in others, so its average score is pushed down less than in a single model.
- Each bag trains 800 trees with 63 leaves, 24,000 trees in total, for four features.

Why treat unlabelled tiles this way? If the labelled positives are a random sample of all positives (the classic Elkan and Noto assumption),

$$
P(\text{labelled} = 1 \mid x) \;=\; c \cdot P(y = 1 \mid x),
$$

where $y$ is the true class and $c$ is the fraction of true positives that got labelled. A model predicting "labelled" therefore ranks tiles in the same order as one predicting "is a site".

![Positive-Unlabelled learning on an illustrative tile grid: 4 of 10 true sites labelled, c = 0.4, and the ranking unchanged by scaling](/imgs/blogs/kaggle-openai-to-z-challenge-winners-11.webp)

What the constant does break is calibration: a score of 0.3 is not a 30% chance of a site. The [LightGBM deep dive](/blog/machine-learning/traditional-machine-learning/lightgbm-deep-dive) covers the booster itself.

The run log reports the only metrics of this entry:

| Metric (random 25% hold-out) | Value |
| --- | --- |
| AUC | 0.9513 |
| Average precision | 0.8388 |
| Accuracy at 0.5 | 0.8868 |

Read them with care. The split is **random, not spatial**, and geoglyphs come in clusters, so a held-out site often has a training neighbour with nearly the same elevation, soil and rivers. Unlabelled points also count as negatives here. The number says "separates known geoglyph country from random Acre", not "finds unknown geoglyphs".

### Stage 3: fusion, and why one input does nothing

Tiles scoring at least 0.90 and lying more than 3 km from known sites are grouped into 20 km super-tiles; 26 make the shortlist, with 294 points. OpenAI's **o3** picks one, tile 602. Stage 1 runs there again and yields four candidates. Each gets the average of Pglyph and the LightGBM probability.

![GlyphTrack's four tile-602 candidates: Pglyph is almost flat, so the fused score follows the landscape probability](/imgs/blogs/kaggle-openai-to-z-challenge-winners-17.webp)

```python
# GlyphTrack's last step on its own four candidates (values from the run log).
rows = {19297: (0.926, 0.915), 22058: (0.929, 0.702),
        6572: (0.918, 0.608), 20094: (0.922, 0.166)}     # id: (Pglyph, LightGBM proba)
rank = lambda key: sorted(rows, key=key, reverse=True)
for i, (g, p) in rows.items():
    print(f"{i:6d}  Pglyph {g:.3f}  proba {p:.3f}  fused {(g + p) / 2:.3f}")
print("fused order   ", rank(lambda i: sum(rows[i]) / 2))
print("proba alone   ", rank(lambda i: rows[i][1]))
print("Pglyph alone  ", rank(lambda i: rows[i][0]))
spread = lambda k: max(r[k] for r in rows.values()) - min(r[k] for r in rows.values())
print(f"spread: Pglyph {spread(0):.3f}, proba {spread(1):.3f}")
```

```console
 19297  Pglyph 0.926  proba 0.915  fused 0.921
 22058  Pglyph 0.929  proba 0.702  fused 0.816
  6572  Pglyph 0.918  proba 0.608  fused 0.763
 20094  Pglyph 0.922  proba 0.166  fused 0.544
fused order    [19297, 22058, 6572, 20094]
proba alone    [19297, 22058, 6572, 20094]
Pglyph alone   [22058, 19297, 20094, 6572]
spread: Pglyph 0.011, proba 0.749
```

The fused order is the landscape order. This follows from the design: the four points were *selected* for extreme Pglyph, so they all have nearly the same Pglyph, and an average of a constant and a variable ranks by the variable. The micro-relief engine works as a gate, not a vote. Averaging ranks, or multiplying calibrated odds, would let it speak.

### What o3 got right and wrong

This is the only winner that publishes full LLM transcripts, which makes it the best place to see what an LLM adds. The model gets the 26-tile table and picks one; later it gets the four-row table plus an annotated elevation image and ranks the points. Its order is 19297, 22058, 6572, 20094: again the LightGBM order.

Some of its reasoning can be checked against the run's own data:

- It quotes tile 602's probabilities and elevations correctly.
- It calls 602's score "2nd highest in the set". It is 4th, behind tiles 615, 671 and 653.
- It says a point's 161.6 degree aspect is 2 degrees from the June solstice sunrise. At that latitude the solstice sunrise azimuth is about 66 degrees.
- It cites terrain images "we produced in 2023", which a model cannot have done, plus diary quotations and interviews with no source. I would treat these as invented until someone finds them.

The second prompt invites this: it asks for "colonial diaries, Indigenous oral maps" and "mythological research" without requiring a link for each claim.

### Evolution

An earlier [Checkpoint 2 notebook](https://www.kaggle.com/code/ceeluna/checkpoint-2-pixels-palms-and-the-past) used a 90 m elevation model, 9 km tiles, peach-palm records as a marker of past settlement, and clusters of odd *canopy* height. The final version moved from canopy to ground residuals, added phosphorus, and replaced the rules with the PU model.

A 2026 [IEEE paper](https://doi.org/10.1109/ACDSA67686.2026.11467833) by the same group goes further. Its abstract describes ditch-shaped matched filters, spatial block cross-validation and reciprocal-rank fusion. Those repair the two weaknesses above, the random split and the flat average. I read only the abstract, and none of it was in the competition entry.

**Assessment.** The residual idea is the most original in the top five, and the most transferable to forest nobody has flown. But the measured strength (AUC 0.95) belongs to the ordinary landscape model, and the original half rests on one tile. Compared with Black Bean, it needs no image model and explains itself with four features; it covers one state instead of a basin, and ends with four points instead of 66. The writeup's short length probably hurt on clarity, but the notebook, its log and its LLM transcripts are public, and no lower-placed entry shows its candidates' scores that openly.

## 8. 3rd place: mxsx, borrowing labels from the Maya

![mxsx's label transfer: Chactun tile counts to scale, the same 240 m footprint at two resolutions, the Maya-to-Amazon class mapping, and the Brazilian lidar search area](/imgs/blogs/kaggle-openai-to-z-challenge-winners-14.webp)

### The intuition

Maja Somrak's entry starts where the 30 m approach stops. If small earthworks need 1 m lidar, the detector must be trained on high-resolution lidar, and the best labelled archaeological lidar is Maya, not Amazonian. The **Chactun** dataset from Mexico has more than 12,000 annotated structures (the writeup's figure) in three classes: building, platform and aguada (a water reservoir). Train segmentation there, map Amazonian feature types onto those classes, fine-tune on a few Amazonian examples, and search Brazilian lidar.

She knew the data from the inside: she is a co-author of the [Chactun dataset paper](https://www.nature.com/articles/s41597-023-02455-x) and co-organised the [2021 Maya segmentation challenge](https://arxiv.org/abs/2208.03163) built on it.

### The mechanism

- **Chactun data.** 2,094 tiles of 480x480 px at 0.5 m, which is 240 m on the ground. 1,343 tiles contain buildings, 1,131 platforms and only 78 aguadas (tiles can hold several classes), so aguada tiles were rotated, mirrored and scaled.
- **Cleaning.** Tiles that seemed to hold *unlabelled* structures (terraces, causeways) were dropped, leaving 1,303, a cut of 791 or about 38%. An unlabelled wall teaches the model that walls are background. She trained on both sets; which one won is not in the writeup.
- **Three relief layers.** Slope, sky-view factor and positive openness replace the raw height. Sky-view factor measures how much sky a point "sees", so a ditch floor stands out at any sun angle.
- **Few-shot fine-tune** on hand-labelled tiles from known sites in the [Tapajós National Forest lidar set](https://doi.org/10.3334/ORNLDAAC/1514). The number of tiles is not given.
- **Search area.** The [Sustainable Landscapes Brazil lidar](https://doi.org/10.3334/ORNLDAAC/1644), about 125 GB and 3,125 km². The writeup says 3,154 terrain-model files; the data guide lists 3,152 raw `.laz` point clouds plus two index files, so terrain models had to be computed first. Tiles are 240x240 px at 1 m, kept only within 10 km of rivers and lakes and away from modern land use.

The class mapping is the intellectual core, and it is a judgement table, not a model:

| Amazonian feature | Mapped to | Reason given |
| --- | --- | --- |
| Geoglyphs, mounds, raised platforms, causeways | Platform | Raised or embanked surfaces |
| Circular and rectangular villages | Building | Individual house structures around a plaza |
| Water reservoirs | Aguada | Same function |
| Fish weirs, shell middens, terraces | Marked "?" | Unclear signal in lidar |
| Amazon Dark Earths | Excluded | A soil change with no discrete relief |

The question marks are a strength. A reader learns what the detector cannot see before looking at any output.

### The ablation behind the three layers

The writeup states the layer choice without a number, but the number exists. Somrak's own [2020 Remote Sensing paper](https://www.mdpi.com/2072-4292/12/14/2215) (CC BY) tested 48 settings of a VGG-19 on Maya lidar. The task was classifying cropped structures into four classes, not segmentation. The half with a 2-pixel margin around each structure:

![Somrak et al. 2020, 2-pixel buffer: accuracy across 24 scenarios, by relief visualisation, augmentation and number of frozen layers](/imgs/blogs/kaggle-openai-to-z-challenge-winners-18.webp)

| Relief picture | No aug, 3 frozen | No aug, 5 frozen | Aug, 3 frozen | Aug, 5 frozen |
| --- | --- | --- | --- | --- |
| VAT | 0.94 | 0.95 | 0.81 | 0.91 |
| Flat VAT | 0.92 | 0.70 | 0.87 | 0.83 |
| VAT-HS (one blended image) | 0.95 | 0.98 | 0.95 | 0.95 |
| VAT-HS channels (slope, sky-view, openness) | **0.99** | 0.85 | 0.94 | **0.96** (chosen) |
| RRIM | 0.84 | 0.96 | 0.92 | 0.93 |
| Local dominance | 0.49 | 0.45 | 0.44 | 0.44 |

Three things to take from it:

- **The picture you feed the network matters most.** Averaged over settings, relief types range from 0.46 to 0.96. Averaged over relief types, the training settings range only from 0.82 to 0.86.
- **Cells are noisy.** The same three-channel input scores 0.99 or 0.85 when only the number of frozen layers changes. With one run per cell, gaps of a few points mean little.
- **The authors did not pick the maximum.** They chose 0.96, with augmentation and five frozen layers, using per-class recall as well as accuracy. That is good practice when single cells are this noisy.

The three-channel choice has a second benefit. Sky-view factor, openness and slope do not depend on a light direction, so tiles can be rotated and mirrored without creating impossible shadows. That is exactly the augmentation the Amazon entry used for its rare aguadas.

What accuracy should you expect from such a model? In the 2021 challenge on this dataset, the best team reached a mean intersection-over-union of 0.8341, with 0.7651 on platforms and 0.753 on buildings. Those are **other teams' models on Maya data**. No Amazon score exists.

### What is missing

The architecture, hyperparameters and any result were deferred to GitHub ("See more on Github"), and that repo returns **HTTP 404**, with no archive copy or fork that I could find. There is no candidate count and no list of sites. The writeup never mentions an OpenAI model, although the rules required one.

One technical question also stays open. Maya tiles are 0.5 m per pixel and Amazon tiles 1 m, so a 10 m mound is 20 pixels wide in training and 10 at search time. Whether tiles were resampled is not stated. The failure modes you would hit are in [debugging segmentation](/blog/machine-learning/debugging-training/debugging-segmentation).

**Assessment.** This is the strongest domain reasoning in the field: the right resolution, expert labels, a stated reason for every exclusion, and a relief choice backed by her own published ablation. It is also the least verifiable of the top three, because the results lived in a repo that vanished. Against Black Bean, its pixels are thirty times finer, but it can look only where someone has already flown, about 3,000 km² of more than 6 million. The transfer idea generalises well: find the field that already paid for labels, then write down which classes survive the move.

## 9. 4th place: Archaios, a cloud lab for archaeologists

![Archaios in three panels: a processed lidar hillshade, four LLM agents around one table with RAG over 100+ field reports, and a confidence gauge (needle illustrative)](/imgs/blogs/kaggle-openai-to-z-challenge-winners-9.webp)

### The idea

Archaios is not a discovery run, it is a **tool**. The writeup calls today's lidar-to-interpretation process "complex, tedious, and heavily dependent on expert manual interpretation". So CloudJas, a one-person team, built an Azure platform where an archaeologist uploads a point cloud plus field reports and gets back relief images, an AI reading of them, and a verdict.

It is also the most open of the platforms. The [repo](https://github.com/Cloud-Jas/Archaios) is MIT-licensed, and the author later published a [seven-part engineering series](https://iamdivakarkumar.com/series/archaios/). That lets us compare what is advertised with what runs.

### The pipeline as the code runs it

1. **Upload and orchestrate.** Files arrive in blob storage, Azure Durable Functions coordinate the steps, and a Python container does the lidar work.
2. **Lidar to relief.** Drop height outliers, classify ground points, grid a terrain model at 0.5 m, then render a hillshade and a slope map.
3. **Satellite layers.** Google Earth Engine returns NDVI from Landsat 8 by default, and true and false colour from Sentinel-2, for 1 km around the site.
4. **Image analyst.** A vision model reads the hillshade and slope images, and separately the satellite images. It returns features, each with a confidence it assigns itself.
5. **Four-agent team.** A coordinator, a terrain specialist, an environmental expert and an archaeological analyst discuss the site for at most five rounds.
6. **Verdict.** Approved or rejected, stored in a Neo4j graph.

No model is trained. The chat model is a deployment setting outside the repo; the fallback in code is `gpt-4o`. The filename table hard-codes 71 Brazilian survey codes that match the same public lidar collection mxsx searched, so that collection was clearly the intended input.

### Advertised versus executed

![Archaios, advertised versus executed: eight advertised stages, four switched off and four simpler than described in the shipped code](/imgs/blogs/kaggle-openai-to-z-challenge-winners-19.webp)

I read the repo at commit `eff73f0`. Several headline features exist as functions but are never switched on:

| README or writeup | Shipped code |
| --- | --- |
| Multi-scale local relief model, white top-hat, sharpening | Implemented, all three off by default, never enabled by the pipeline |
| Hillshade averaged over 8 directions | One direction is passed, so the "multi-directional" image equals the plain one |
| Progressive densification with slope thresholds | One pass: lowest point per cell plus a height threshold |
| Outlier removal with neighbour count | A global two-sigma height cut; the neighbour setting is unused |
| Confidence rises when both layers agree | A plain average of the model's own confidences |
| Agents use retrieved field reports | Only the chat assistant searches them; the team sees the user's uploaded text |

This matters for quality. The relief filters are what make a faint ditch visible under a smoothed surface, and the mxsx section showed that the choice of relief picture dominates accuracy. The vision model here gets the plainest one. The repo is public, so any archaeologist can flip `apply_lrm` to true, which is the upside of publishing code.

### The score and the vote, in code

From [`AgenticWorkflowSubOrchestration.cs`](https://github.com/Cloud-Jas/Archaios/blob/eff73f03dfd2ecd9c2fafff2dc687ee078f2f956/src/backend/Archaios.AI.DurableHandler/AgenticWorkflowSubOrchestration.cs#L45-L107) (MIT):

```csharp
var allFeatures = imageAnalysisResult.Values
                .Where(r => r.Features != null && r.Features.Count > 0)
                .SelectMany(r => r.Features)
                .ToList();

if (allFeatures.Count > 0)
{
    averageConfidence = allFeatures.Average(f => f.Confidence);
}
...
var messageText = lastCoordinatorMessage.Message.ToLowerInvariant();

if (messageText.Contains("approved") && !messageText.Contains("not approved")
    && !messageText.Contains("disapproved") && !messageText.Contains("rejected"))
{
    isPossibleArchaeologicalSite = true;
```

- **`SelectMany` flattens both groups into one list.** Topographic and satellite features are pooled, so nothing records that a mound appeared in both. Averaging can even punish agreement: a 0.9 mound plus a matching 0.6 vegetation mark scores 0.75, lower than the mound alone.
- **`Average(f => f.Confidence)` averages self-reports.** The value is multiplied by 100 and saved in a field named `Accuracy`. No ground truth is involved.
- **`Contains("approved")` is the consensus.** There is no vote. The coordinator's last message decides, by keyword.

The agents' prompts are more careful than their tools. The coordinator must never approve on terraces alone, and must not approve without topographic evidence. But the terrain specialist's only instrument is a 5x5 grid of Google elevation points, about 250 m apart, far coarser than the lidar the user uploaded. The image prompt's list of forms (long barrows, motte, Roman roads) is British, with no geoglyphs or ring ditches. Agent debate as a pattern, and why it needs independent evidence per agent, is covered in [debate and critique in multi-agent systems](/blog/machine-learning/ai-agent/debate-and-critique-multi-agent); the retrieval half is in [building an effective RAG system](/blog/machine-learning/large-language-model/how-to-build-effective-rag-system).

### Budget and evidence

The author's [lidar post](https://iamdivakarkumar.com/archaios-lidar-processing-pdal/) gives an example of a 2.3 GB, 42-million-point file taking about 18 minutes, and the [agents post](https://iamdivakarkumar.com/archaios-multi-agent-collaborative-intelligence/) calls the team "surprisingly effective at filtering out false positives", without a number. The writeup lists no coordinates, no candidate count and no test on known sites; its findings section is one hillshade image. In [OpenAI's finalist video](https://www.youtube.com/watch?v=0Ka-Je6mIs8) the author speaks of around 100 potential sites, but I found no list. Example findings were added to the README in August 2025, after the deadline.

**Assessment.** The engineering is real and useful: a repeatable path from raw point cloud to relief image, built by one person. As evidence for a discovery it is the weakest kind, because every score traces back to a language model's opinion of its own output. Compare Black Bean: its models are cruder, but their 70% was measured on labels. The missing experiment was cheap: feed the platform 20 known geoglyphs and 20 empty tiles, then report how many the team approved.

## 10. 5th place: TerraReveal, a writeup its own export does not support

![TerraReveal's two sites to scale in the app's 1 degree SRTM box, with an inset showing a 30 m pixel dwarfing the 11 m precision of the coordinates](/imgs/blogs/kaggle-openai-to-z-challenge-winners-10.webp)

### What it claims

In the **Peru** Amazon (the brief focused on Brazil), **12 high-confidence anomalies**, two highlighted. Site 5 at (-11.7123, -69.5678) is a "large elevated earthwork" at 0.90 confidence; Site 4 at (-11.3567, -69.2134) is a "geometric settlement complex" at 0.85.

The described stack is the most ambitious of the five: a CNN finds patterns, GPT-4.1 interprets, o3 and o4-mini reason about geometry, and XGBoost sets the final confidence. The data are Sentinel-2, SRTM and OpenTopography lidar. The writeup adds "cryptographic hash logging for reproducibility" and says all anomalies were "validated within ±50m spatial tolerance". There is no public repo, but the entry attached its checkpoint exports, and the web app's JavaScript is readable by anyone.

### What the public artifacts show

![TerraReveal's checkpoint export decoded: five fixed sites, confidence equal to 0.70 plus 0.05 times the index, and a hash that never changes](/imgs/blogs/kaggle-openai-to-z-challenge-winners-20.webp)

I downloaded the attached [checkpoint export](https://storage.googleapis.com/kaggle-forum-message-attachments/3235401/22990/checkpoint2_submission_CP1_1751103070036.json) and the [live app](https://www.terrareveal.com/) bundle, and re-checked both on 2026-12-25.

**The sites are constants.** The export holds five sites, not 12. In the bundle, the function that generates them starts from five typed-in coordinates, and Sites 4 and 5 are the last two. Each site's confidence is `.7+s*.05`, where `s` is its position in the list. The radius grows by 20 m per position, and the "detection method" alternates between elevation and optical. No pixel or elevation value enters.

**The hash cannot change.** It keeps the first 16 characters of a base64 string that always begins the same way. Ported to Python:

```python
# TerraReveal's client-side export logic, ported from its public JS bundle.
import base64, json, re

def repro_hash(datasets, coords):
    n = {"datasets": sorted(datasets),
         "coordinates": sorted(({"lat": a, "lon": b} for a, b in coords), key=lambda c: c["lat"])}
    s = base64.b64encode(json.dumps(n, separators=(",", ":")).encode()).decode()
    return re.sub(r"[^a-zA-Z0-9]", "", s)[:16]

print(repro_hash(["srtm_a", "sentinel2_b"], [(-11.7123, -69.5678)]))
print(repro_hash(["other_x"], [(-3.0, -60.0), (5.0, 5.0)]))
print(repro_hash([], []))
print(base64.b64decode("eyJkYXRhc2V0cyI6"))
print([0.7 + i * 0.05 for i in range(5)])
```

```console
eyJkYXRhc2V0cyI6
eyJkYXRhc2V0cyI6
eyJkYXRhc2V0cyI6
b'{"datasets":'
[0.7, 0.75, 0.7999999999999999, 0.85, 0.8999999999999999]
```

Three different inputs, one hash; it decodes to the opening of the JSON object. The last line is the giveaway: the submitted export contains exactly these confidences, floating-point tails included.

**The tolerance test compares the list with itself.** It reruns the same function and measures how far the sites moved. Constants do not move, so the ±50 m check passes by construction.

| Writeup says | Public artifacts show |
| --- | --- |
| 12 anomalies | Five in every export |
| GPT-4.1, o3 and o4-mini | Export lists `gpt-4o-mini`; the string "o4-mini" is absent from the bundle |
| CNN plus XGBoost scoring | "XGBoost" is absent from the bundle; confidence is a formula |
| Prompts to OpenAI models | Checkpoint prompts are built and logged, not sent; a separate demo routine sends two sites to `gpt-4o-mini` |
| OpenTopography lidar | A 30 m SRTM request through OpenTopography; no lidar tile ID |
| Fully open source | No public repo found |

**What this does not prove.** The app's server functions are offline, so I cannot see what they did, and offline work may exist that was never published. The app itself says "Data displayed is simulated for demonstration purposes". The fair conclusion is narrow: the exported sites and scores were not produced by a detector in any code that is public.

### Why it still matters

**What it bought.** A polished map, two named coordinates and the right vocabulary were enough for a top-five place among 225 teams. The panel gave no comment on this entry, so whether anyone opened the export is unknown.

**Assessment.** As a method there is nothing to transfer. As a checklist for reviewers it is excellent, because each defect takes minutes to find. Change one input and see whether the hash changes. Look for confidences in even steps. Ask what a validation test would need to see in order to fail. Compare the precision too: four decimals of latitude is about 11 m, from inputs whose finest pixels are 10 to 30 m. Places 1 and 2 have flaws you can measure *because* their artifacts respond to data; that is the difference this section is about.

## 11. The other 220 writeups, grouped

Every team published a writeup: the [writeups tab](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups) lists 225, enumerated through Kaggle's search API on 2026-12-07, so 220 non-winning projects are public. Too many to list, so they are grouped by theme with counts.

How I counted: a keyword pass over each writeup's text, themes tried in the order of the table, each writeup counted once. A keyword is a mention, not proof that the method worked, and a borderline project (a lidar study that also quotes a diary) lands in the first theme it matches. The median non-winning writeup is 383 words long.

| Theme (first match wins) | Non-winners | Winners in it | All 225 |
| --- | --- | --- | --- |
| Trained ML detector (CNN, segmentation, boosted trees) | 47 | 1st, 2nd, 3rd, 5th | 51 |
| Historical sources in the loop (diaries, colonial maps) | 52 | 4th | 53 |
| Lidar relief read by eye or by rules | 41 | none | 41 |
| Satellite indices and global DEM, no trained model | 24 | none | 24 |
| Other leads (rivers, trees, Google Earth sightings) | 8 | none | 8 |
| Stub under 120 words | 48 | none | 48 |
| **Total** | **220** | **5** | **225** |

![All 225 writeups by theme, each counted once by keyword: 4 of 5 winners sit on the trained-detector bar](/imgs/blogs/kaggle-openai-to-z-challenge-winners-12.webp)

**Trained detectors (47 non-winners, 51 with the winners).** The closest in spirit to the top three. [Harvey Cross](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/47-archaeological-sites-in-the-brazilian-amazon-fo) built hillshades in QGIS from public lidar point clouds around known earthworks, trained a deep CNN image classifier on them and reports 47 sites, "the vast majority of which I believe to be correctly identified new discoveries"; the belief is the author's, not a measurement.

**Historical sources (52 non-winners).** The brief invited colonial diaries, and this was the largest theme. [Amazonia DeepSearch](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/amazonia-deepsearch) made archival books, manuscripts, colonial maps and explorer diaries its core data, with OpenAI models reading them, and is labelled "still in progress". [WahrCo.de to Z](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/wahrco.de-to-z) matched Sentinel-2 and Landsat imagery against Samuel Fritz's late-17th-century maps. One entry is a warning: a [checkpoint draft](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/-checkpoint-2-new-site-discovery-notebook-draft-st) fed coordinates to GPT and got back "diary-style entries reminiscent of explorer journals". That is generated text, not a source; an LLM will happily write the primary document you hoped to find.

**Lidar read by eye or rules (41).** The top-voted writeup of the whole contest (11 votes), [From Logs to Lost Canals](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/from-logs-to-lost-canals-ancient-water-management-) by Samuel Xu, used lidar flown for selective-logging surveys over 115,000 ha of Jamari National Forest and reports canal-like channels, circular ponds and a conical mound in a 4 by 4 km plot. Its full write-up sits in a GitHub README because the file was too large for Kaggle. [Andean Amazon Geoglyphs](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/andean-amazon-geoglyphs) started from Google Earth Pro sightings near Acre and reframed geoglyphs as settlements and fields, not only ceremonial sites.

**Satellite indices and global DEM (24).** [Harsha Explorers](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/discovery-of-potential-undocumented-geoglyphs-in-a) compared pre-2024 and 2024 to 2025 imagery and found geometric clearings in Acre that became visible only after recent deforestation. [Eureka Jones](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/eureka-jones) is the odd one out: following NVIDIA's Eureka framework, an LLM proposes human-readable rules, applies them to labelled points (optical patch, DEM patch, text), and mean accuracy drives 20 rounds of mutation and selection. Unlike most LLM-led entries, it scores the LLM's own judgement against labels.

**Other leads (8).** [Robin Elliott](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/openai-to-z-robin-brazil-nut-tree-detection) proposed a Bayesian prior heatmap over 1 km tiles, then Brazil nut tree density as a marker of past habitation, since the tree co-locates with known earthworks and is visible above the canopy. [The Shadow Square of Amazon](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/the-shadow-square-of-amazon) is a single dark square spotted on Google Earth at 5°05'46"S 66°24'24"W.

**Stubs (48).** Under 120 words each: checkpoint placeholders, titles with a paragraph, and at least one off-topic entry ([a list of places in Tamil Nadu](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/the-top-10-popular-places-in-tamil-nadu)).

**What the field says about the winners.** Three counts stand out. First, the trained-detector theme holds 51 of 225 writeups (about 23%) but 4 of the 5 winners. Second, votes did not predict the panel: the top-voted writeup did not place, Black Bean had 10 votes and the other four winners 1 to 3 each. Third, the data mentions across the 220 non-winners: lidar 138, Sentinel-2 108, NDVI 86, a 30 m DEM 73, historical texts 70, GEDI 38. Historical sources were common, yet the only winner that used them placed 4th, and GEDI, GlyphTrack's key input, appears in fewer than a fifth of the field.

## 12. Where the LLM sat, and why that predicts the order

![Where the OpenAI model sat in each winner's pipeline: four stages per row, LLM badges marked, clustering in the lower places](/imgs/blogs/kaggle-openai-to-z-challenge-winners-8.webp)

The figure marks every stage where a **writeup** puts an OpenAI model, and the badge counts read 1, 1, 0, 3, 2 from 1st to 5th. The code shifts two rows:

| Place | What the LLM decides, per the public code |
| --- | --- |
| 1st, Black Bean | Nothing; it writes the description after selection |
| 2nd, GlyphTrack | Which one of 26 shortlisted tiles to search, then the final order of 4 points (it matched the LightGBM order) |
| 3rd, mxsx | Not stated |
| 4th, Archaios | Which features exist, how confident to be, and approve or reject |
| 5th, TerraReveal | Nothing in the exported checkpoint; sites and scores are constants |

So the clean story "less LLM, higher place" needs a footnote: 2nd place gave o3 a real decision. The pattern that survives is narrower. In the top two, a trained model scored the candidates first and the LLM worked from those scores. In 4th place, the LLM's own opinion *was* the score.

The point is not that LLMs are bad at archaeology; it is **what an LLM's output can be checked against**. A 70% validation accuracy and an AUC of about 0.95 are numbers on labels, even if both splits were optimistic. A four-agent consensus on "archaeological authenticity" is text, and so is a confidence the model gives itself. When judges must "retrace and verify every step", a stage whose output cannot be scored adds presentation but subtracts evidence.

## 13. What the host and the forum taught everyone

- **The checkpoints post** (578996) carried the "two independent methods" advice the top two built on, plus early-sharing prizes.
- **The gate** made public IDs mandatory, but it checked that sources were *listed*, not that the results used them. TerraReveal's export passes that test.
- **The winners post** (602618, 144 words) names only Black Bean. Bogdanov wrote in the thread that all submissions were "reviewed by hand". Participants asked for scores and feedback; I found none published.

### The part the rubric left out

The contest drew strong criticism in Brazil, and it belongs in any honest account. In May 2025 the [Brazilian Archaeology Society](https://18horas.com.br/wp-content/uploads/2026/06/Nota-SAB-1-1.pdf) wrote that the call could encourage illegal research, since archaeological work in Brazil needs authorisation from the heritage agency IPHAN. Critics also said that [local and Indigenous communities had not been consulted](https://techpolicy.press/unpacking-openais-amazonian-archaeology-initiative). National Geographic reports that Brazil's Ministry of Indigenous Peoples asked OpenAI to halt the contest until it clarified its aims, and that OpenAI answered that it followed local law and that all the data was already public. In July 2026 federal prosecutors [opened a procedure](https://terrabrasilnoticias.com/2026/07/mpf-investiga-openai-por-desafio-de-ia-que-incentivou-busca-por-sitios-arqueologicos-na-amazonia/), citing the risk of looting at unprotected sites.

The launch page also promised the winners a chance to go into the field with local archaeologists. That line later disappeared, and I found no report of a visit. For an engineer the lesson is practical: publishing exact coordinates of possible heritage sites is itself an act with consequences, and "the data is public" does not settle who should have been asked.

## 14. What did not work, or was missing

Aggregated across the five entries and their public code:

| Gap | Who | Consequence |
| --- | --- | --- |
| Labels not checked by an archaeologist | Black Bean, self-reported | Catalogue noise and duplicates trained in unchecked |
| Random split on clustered sites | Black Bean, GlyphTrack | Validation numbers are optimistic |
| No chance baseline for agreement | Black Bean | 66 pairs look stronger than they are |
| Fusion of a flat score with a varying one | GlyphTrack | The original detector does not affect the ranking |
| Advertised steps not switched on | Archaios | The LLM sees plainer images than described |
| Checks that cannot fail | TerraReveal | A constant hash and a self-comparison prove nothing |
| Method detail outside the writeup | GlyphTrack, mxsx (404), Archaios | Readers must chase links; one is dead |
| No labelled evaluation of an LLM stage | Archaios, TerraReveal | Scores with nothing to check against |
| Field or independent verification | All five | Every site is a hypothesis |

## 15. Lessons that transfer

1. **When nobody holds the answer key, manufacture evidence from disagreeing instruments.** Black Bean's elevation-versus-optical pairing and GlyphTrack's micro-versus-landscape average are the host's two-methods checkpoint made literal.
2. **Borrow labels before you invent them.** Published catalogues (1st), PU learning over known positives (2nd) and a Maya dataset (3rd) are three ways to train when the target has no labels.
3. **An instrument's error can be your signal.** GlyphTrack modelled canopy-induced DEM bias and used the residual as the feature; the move works wherever a cheap sensor is biased in a learnable way.
4. **Put the LLM where its output does not need to be scored.** Describing a candidate is a fine LLM job; deciding it is authentic is not, unless you can evaluate that decision.
5. **Hand experts a short, ranked, checkable list, with the evidence inside the writeup.** 66 candidates with an explorer beat an unbounded platform; a 404 repo costs auditability.
6. **Agreement needs a null model.** Before calling two signals "independent confirmation", shuffle one of them and count again. For the winning entry that ten-minute test explains two thirds of the matches.
7. **Test your checks.** A reproducibility hash should change when the input changes, and a validation should be able to fail. If neither is true, it is decoration.

### If you enter a hackathon like this

- Upload the exact code version that made the submission, and run it once from a clean clone.
- Clear the gate first: list every dataset with its tile ID, scene ID or DOI in one table.
- Report one honest number on held-out labels, split by region, and say what chance is.
- State your candidate count and give coordinates at the precision your pixels support.
- Use the sponsor's model visibly but at the end, and name the version.
- Say plainly what you did not verify. Black Bean did, and won.

Other judged hackathons in this series: [Gemma impact hackathons](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-impact-hackathons-winners), [Tunix Hack](/blog/machine-learning/learn-from-kaggle/kaggle-tunix-hack-reasoning-winners), [early Gemma and Gemini hackathons](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-gemini-early-hackathons-winners), [BigQuery AI](/blog/machine-learning/learn-from-kaggle/kaggle-bigquery-ai-hackathon-winners) and [Measuring Progress Toward AGI](/blog/machine-learning/learn-from-kaggle/kaggle-measuring-agi-cognitive-abilities-winners).

## References

Places come from the prize tags in Kaggle's hackathon API and the winners post; there are no public scores.

**Competition**

- [Overview](https://www.kaggle.com/competitions/openai-to-z-challenge)
- [Winners post](https://www.kaggle.com/competitions/openai-to-z-challenge/discussion/602618)
- [Thank-you and next steps](https://www.kaggle.com/competitions/openai-to-z-challenge/discussion/587178)
- [Checkpoints and early-sharing prizes](https://www.kaggle.com/competitions/openai-to-z-challenge/discussion/578996)
- [All 225 writeups](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups)
- [Finalist video, OpenAI](https://www.youtube.com/watch?v=0Ka-Je6mIs8)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Black Bean | [writeup](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/amazon-archeological-site-discovery-a-deep-learnin) | [repo](https://github.com/tianmiao11/amazon-archaeology-explorer/) · [training script](https://github.com/tianmiao11/amazon-archaeology-explorer/blob/6819a9d0b4da8db1f5c723761e580b744f95b83a/00_code/train/train_dem_resnet.py#L72-L119) | [explorer](https://tianmiao11.github.io/amazon-archaeology-explorer/) · [video](https://www.youtube.com/watch?v=evNM9eyw0-k) |
| 2nd | Commencis, GlyphTrack | [writeup](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/glyphtrack-detection-of-anomalies-under-canopy) | [notebook](https://www.kaggle.com/code/ceeluna/glyphtrack-detection-of-anomalies-under-canopy) · [Checkpoint 2](https://www.kaggle.com/code/ceeluna/checkpoint-2-pixels-palms-and-the-past) | [IEEE paper, 2026](https://doi.org/10.1109/ACDSA67686.2026.11467833) |
| 3rd | mxsx | [writeup](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/amazonian-archaeology-discovery) | repo removed (404) | [2020 ablation paper](https://www.mdpi.com/2072-4292/12/14/2215) |
| 4th | CloudJas, Archaios | [writeup](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/archaios-explore-hidden-world-with-open-ai) | [repo](https://github.com/Cloud-Jas/Archaios) · [scoring code](https://github.com/Cloud-Jas/Archaios/blob/eff73f03dfd2ecd9c2fafff2dc687ee078f2f956/src/backend/Archaios.AI.DurableHandler/AgenticWorkflowSubOrchestration.cs#L45-L107) | [blog series](https://iamdivakarkumar.com/series/archaios/) · [lidar post](https://iamdivakarkumar.com/archaios-lidar-processing-pdal/) · [agents post](https://iamdivakarkumar.com/archaios-multi-agent-collaborative-intelligence/) |
| 5th | GnosisPoet, TerraReveal | [writeup](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/terrareveal) | no repo; [checkpoint export](https://storage.googleapis.com/kaggle-forum-message-attachments/3235401/22990/checkpoint2_submission_CP1_1751103070036.json) | [live app](https://www.terrareveal.com/) |

**Other writeups cited**

- [Harvey Cross](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/47-archaeological-sites-in-the-brazilian-amazon-fo)
- [Amazonia DeepSearch](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/amazonia-deepsearch)
- [WahrCo.de to Z](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/wahrco.de-to-z)
- [Checkpoint draft](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/-checkpoint-2-new-site-discovery-notebook-draft-st)
- [From Logs to Lost Canals](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/from-logs-to-lost-canals-ancient-water-management-)
- [Andean Amazon Geoglyphs](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/andean-amazon-geoglyphs)
- [Harsha Explorers](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/discovery-of-potential-undocumented-geoglyphs-in-a)
- [Eureka Jones](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/eureka-jones)
- [Robin Elliott](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/openai-to-z-robin-brazil-nut-tree-detection)
- [The Shadow Square of Amazon](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/the-shadow-square-of-amazon)
- [A list of places in Tamil Nadu](https://www.kaggle.com/competitions/openai-to-z-challenge/writeups/the-top-10-popular-places-in-tamil-nadu)

**Data**

- [Chactun dataset paper (Kokalj et al., 2023)](https://www.nature.com/articles/s41597-023-02455-x)
- [Sustainable Landscapes Brazil lidar](https://doi.org/10.3334/ORNLDAAC/1644)
- [Tapajós lidar](https://doi.org/10.3334/ORNLDAAC/1514)
- [Jacobs geoglyph list](https://jqjacobs.net/archaeology/geoglyph.html)

**Papers**

- [More than 10,000 earthworks (Peripato et al., 2023)](https://www.science.org/doi/10.1126/science.ade2541)
- [Predicting Amazonian sites with machine learning (Walker et al., 2023)](https://peerj.com/articles/15137)
- [Unpublished sites in the Peruvian Amazon](https://www.nature.com/articles/s41597-021-01067-7)
- [Low-density urbanism in the Bolivian Amazon](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9177426)
- [Mound villages of Acre](https://journal.caa-international.org/articles/10.5334/jcaa.45)
- [Discover the Mysteries of the Maya challenge (2022)](https://arxiv.org/abs/2208.03163)

**Press and criticism**

- [National Geographic on the winners](https://www.nationalgeographic.com/science/article/amazon-openai-competition-archaeology-machine-learning-artificial-intelligence)
- [Brazilian Archaeology Society letter](https://18horas.com.br/wp-content/uploads/2026/06/Nota-SAB-1-1.pdf)
- [Tech Policy Press analysis](https://techpolicy.press/unpacking-openais-amazonian-archaeology-initiative)
- [Federal prosecutors open a procedure](https://terrabrasilnoticias.com/2026/07/mpf-investiga-openai-por-desafio-de-ia-que-incentivou-busca-por-sitios-arqueologicos-na-amazonia/)

**Related posts on this blog**

- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [Gpt-oss red-teaming challenge](/blog/machine-learning/learn-from-kaggle/kaggle-gpt-oss-red-teaming-challenge-findings)
- [Why convolution works](/blog/machine-learning/computer-vision/why-convolution-works)
- [LightGBM deep dive](/blog/machine-learning/traditional-machine-learning/lightgbm-deep-dive)
- [Debugging segmentation](/blog/machine-learning/debugging-training/debugging-segmentation)
- [Debate and critique in multi-agent systems](/blog/machine-learning/ai-agent/debate-and-critique-multi-agent)
- [Building an effective RAG system](/blog/machine-learning/large-language-model/how-to-build-effective-rag-system)
- [Gemma impact hackathons](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-impact-hackathons-winners)
- [Tunix Hack](/blog/machine-learning/learn-from-kaggle/kaggle-tunix-hack-reasoning-winners)
- [Early Gemma and Gemini hackathons](/blog/machine-learning/learn-from-kaggle/kaggle-gemma-gemini-early-hackathons-winners)
- [BigQuery AI](/blog/machine-learning/learn-from-kaggle/kaggle-bigquery-ai-hackathon-winners)
- [Measuring Progress Toward AGI](/blog/machine-learning/learn-from-kaggle/kaggle-measuring-agi-cognitive-abilities-winners)
