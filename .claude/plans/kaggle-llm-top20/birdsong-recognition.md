# Cornell Birdcall Identification (2020): writeup enumeration

- Slug: `birdsong-recognition` (Kaggle competition, 2020-06-15 to 2020-09-15, 1,390 teams, USD 25,000)
- Existing deep coverage: `.claude/plans/kaggle-audio-writeup-bank-part2.md`, H2 `## Cornell Birdcall Identification (birdsong-recognition)` (facts, top 10, decision logs for ranks 1 to 3, a technique block for every writeup). This file does not repeat that detail.
- Post: `content/blog/machine-learning/learn-from-kaggle/kaggle-cornell-birdcall-identification-solutions.md` (2026-12-08).
- Count: 21 writeups found, all covered in the post (top 10 in full subsections; ranks 13, 17, 18, 21, 33, 36, 39, 43, 52, 101, 165 as technique paragraphs). Forum topics 183265 (solution index) and 183216 (public-weights remark) are not writeups.

## Writeups by private rank

| Priv rank | Team | Private | Public rank | Writeup | Approach (one line) |
|---|---|---|---|---|---|
| 1 | Ryan Wong | 0.681 | 7 | ryan-wong-1st-place-solution | DenseNet121 SED, 30 s clips, 13 models, 4-of-13 vote, clip AND frame threshold 0.3 |
| 2 | Niw | 0.677 | 3 | niw-2nd-place-solution | Hand-cleaned 20k files, field-like augmentation, file-level boost |
| 3 | Is this a Pigeon? | 0.675 | 4 | is-this-a-pigeon-3rd-place-solution | Union-target mixup, test-derived backgrounds, neighbour-window sum, top-3 cap |
| 4 | [DimaBert]UsuSani | 0.670 | 6 | dimabert-ususani-4-th-place-solution | EfficientNet B3 to B5 on logmel + deltas, checkpoint averaging |
| 5 | The Birds by Alfred Hitchcock | 0.669 | 5 | the-birds-by-alfred-hitchcock-5th-place-solution | Test-like validation with 50/60/80% nocall, PANNs on long clips |
| 6 | Deepでポン | 0.668 | 2 | deep-6th-place-solution-and-some-thoughts | 3-stage label correction with SED, 11 EMA models |
| 7 | [CP-JKU] Three Geese and a GAN | 0.668 | 13 | cp-jku-three-geese-and-a-gan-7th-place-solution-wr | BirdCLEF 2018 SED + PANN CNN, 20 s then 5 s two-stage inference |
| 8 | 这也太难了吧 | 0.663 | 15 | 8th-place-solution | 3-clip mixing, SED pseudo strong labels for secondary-label files |
| 9 | Dee is a BIRD | 0.658 | 11 | dee-is-a-bird-9th-place-solution | Noisy-Student EfficientNet + GRU + attention, retrained-attention ensemble |
| 10 | Barázdabillegető | 0.649 | 20 | bar-zdabilleget-10th-place-solution | CNN14 with additive noise datasets, per-class threshold tweaks |
| 13 | TMZ | n/a | n/a | tmz-13th-place-digest | Two-stage hot slices, union ensemble, nobird vote |
| 17 | 甜过初恋 | n/a | n/a | 17th-place-solution-file-level-post-process | File-level three-threshold post-process |
| 18 | Birdcall of Duty | n/a | n/a | birdcall-of-duty-18th-place-solution-efficientnet- | 265th nocall class from freefield1010, synthetic CV |
| 21 | HOPE | 0.632 | ~360 | hope-21st-place-write-up-stack-up | 1 s pseudo-labelled clips stacked into 5 s mixtures |
| 33 | adityasinha | n/a | n/a | adityasinha-33rd-place-solution | Three mel window sizes as channels, nocall class |
| 36 | Oriental Honey-buzzard | n/a | n/a | oriental-honey-buzzard-36th-place-solution | Power-domain mixup, binary call/nocall model |
| 39 | Colibri | 0.622 | 1 | colibri-39th-place-solution-top1-at-public | Whole-file self-attention, logsumexp pooling |
| 43 | (YouTube link team) | n/a | n/a | https-youtu-be-c8veywrbbzy-43rd-place-solution | Random Butterworth filters, ONNX |
| 52 | yuvaramsingh | n/a | n/a | yuvaramsingh-my-solution-for-my-first-medal-silver | ResNet18 SED, adaptive pooling |
| 101 | В питере - пить | 0.616 | n/a | 101st-place-solution-top-8 | ResNeSt50 + MobileNetV2, secondary labels |
| 165 | Takamichi Toda | n/a | n/a | takamichi-toda-167-place-solution | DenseNet attention head, SWA |
