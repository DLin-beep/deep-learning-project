# BSCD-FSL leaderboard: DINO ViT-S, 5-way 1- and 5-shot

Collected 2026-10-29, before any run, to fix the number to beat for `pilot/16_adaptation/plan.md` and
`docs/best-recipe-plan.md`. Patch sizes were added the same day, from each paper's code (see "Patch size and input").
- Every number comes from the paper that produced it, read from its own table and checked against its PDF or HTML.
- A row that later papers copy is listed once, under the paper that produced it.
- Nothing here was re-run.
- "—" means not reported. ± is a 95% interval where a paper prints one.

## The number to beat

**ISIC 5-way 5-shot: 55.28, REAP (Yi et al., ICML 2025).**
- **Setup.** DINO ViT-S/16 at 224 px on ImageNet-1k (confirmed in its code), trained on miniImageNet; inductive;
  fine-tuned on the support set (16 learnable register tokens).
- **Interval.** Its Table 1 prints none. Its ablation prints ±0.24 for the same cell without fine-tuning; its code
  runs 4,000 episodes.
- **Released code.** It has the miniImageNet stage and a frozen-feature test, but not the fine-tuning behind 55.28 and
  38.67. During training it tests every target and keeps the checkpoint best on each target and on their average,
  which its README tests (target-tuned in its released code).
- **Next best.** AttnTemp and ReCIT 54.91 (both ViT-S/16), DAMIM 54.86 (patch unstated), CD-CLS 54.69 (ViT-S/16).
  Without fine-tuning, AttnTemp's 53.09 is the best.
- **ISIC 1-shot.** 38.67, also REAP.

**Higher, but not directly comparable.**
- 57.81 (Language Does Matter, CVPR 2026) adds an image captioner, ChatGPT-written domain descriptions and a CLIP text
  encoder.
- Transductive rows reach 56.07 (REAP*).
- Source-free ViT-B/16 models (CLIP, PE-Core) reach 56.73 and 61.41.

**Every fine-tuned row either made a choice with target-domain labels or doesn't say how it chose.**
- PMF picked its learning rate on labelled target tasks.
- The AttnTemp, CD-CLS, REAP and ReCIT code keeps checkpoints by target test accuracy.
- The rest don't say.

Our plan makes every choice on development domains, so matching these numbers is harder than the numbers alone
suggest.

## What counts as directly comparable

**Our setting.**
- DINO ViT-S/16, pretrained without labels on ImageNet-1k, then our source stage.
- 5-way, 15 queries per class, 600 episodes.
- Inductive: the queries are never used for training.
- Fine-tuning on the support set is allowed.
- Every hyperparameter is chosen on development domains, never on target data.

**A published row is directly comparable when all of these hold:**
1. Its backbone is DINO ViT-S/16 pretrained on ImageNet-1k, not ViT-S/8, ViT-B or another pretraining.
   - The patch size comes from the paper's code when its text doesn't give it.
   - A row whose patch size can't be established is *probably* comparable when the paper says it follows StyleAdv's or
     PMF's DINO ViT-S, which is /16 in their code.
2. It uses no data or model beyond ImageNet-1k.
   - Supervised training on miniImageNet's 64 classes, which every source-trained row below does, counts as inside
     ImageNet-1k.
   - Language models and captioners count as outside.
3. It is inductive: no unlabelled query images are used at test time. Rows marked * are transductive.
4. It is 5-way with 15 queries per class. Episode counts differ (600 to 16,000). That changes the interval, not the
   expected mean.

**Two things favour a published row.** They are marked, but they don't exclude it; if they did, no fine-tuned row
would remain:
- *Target-tuned*: a hyperparameter or checkpoint was chosen with target-domain labels.
- *Unstated*: how the choices were made, or the fine-tuning recipe, is not given.

## Setup of each paper

| Paper | Training after DINO | Fine-tuning on the support set | How choices were made | Episodes / queries / ± | Code |
|---|---|---|---|---|---|
| PMF, Hu et al., CVPR 2022 | ProtoNet meta-training on miniImageNet, 100 epochs × 2,000 episodes | Whole backbone, Adam, 50 steps (paper) or 100 (README), pseudo-queries from the augmented support set | Learning rate per domain from {0, 1e-4, 1e-3, 1e-2} on 5 labelled target-domain tasks (target-tuned) | 600 / 15 / none printed | [pmf_cvpr22](https://github.com/hushell/pmf_cvpr22), Apache-2.0. The fine-tuning evaluation crashes as published (issues 14, 38, 41). The test size defaults to 128 px. |
| StyleAdv, Fu et al., CVPR 2023 | Style-adversarial meta-training on miniImageNet, 20 epochs × 2,000 tasks, one model per shot | "-FT": all parameters, SGD with momentum 0.9, 20 (1-shot) or 50 (5-shot) iterations, learning rate 0 or 5e-5 | Per-dataset learning rate: how it was chosen is not stated. Meta-training settings were chosen on average target accuracy (target-tuned). | 1,000 / 15 / 95% | [StyleAdv-CDFSL](https://github.com/lovelyqian/StyleAdv-CDFSL), no licence. The ViT code was rewritten in 2025. No ViT checkpoints. |
| FLoR, Zou et al., CVPR 2024 | miniImageNet, AdamW, 400 epochs (not stated separately for ViT) | All parameters, SGD with momentum 0.9 (recipe unstated) | Unstated. The released code picks the epoch on each target's test split (target-tuned). | unstated / 15 / none | [FLoR](https://github.com/Zoilsen/FLoR), ResNet-10 only: no ViT or fine-tuning code |
| AttnTemp, Zou et al., NeurIPS 2024 | Cross-entropy on miniImageNet with attention abandonment, 50 epochs | ✓ rows train a classifier on the support set (recipe unstated) | The test-time temperature settings come from sweeps on target accuracy. The code keeps each target's checkpoint by its test-split accuracy (target-tuned). | 16,000 (code) / 15 / 95% (code) | [Attn_Temp_CDFSL](https://github.com/Zoilsen/Attn_Temp_CDFSL), no licence. The test-time temperature and fine-tuning are not in the code. |
| CD-CLS, Zou et al., NeurIPS 2024 | miniImageNet with domain tokens and an orthogonality loss, 100 epochs | ✓ rows train the classifier and the CLS token on the support set (recipe unstated) | Same test-split checkpoint selection in the code (target-tuned) | 16,000 (code) / 15 / 95% (code) | [CLS_Token_CDFSL](https://github.com/Zoilsen/CLS_Token_CDFSL), no licence; no fine-tuning code |
| DAMIM, Ma et al., AAAI 2025 | Masked image modelling with labels on miniImageNet | All parameters, SGD with momentum 0.9 (recipe unstated) | Unstated | unstated | No public code |
| REAP, Yi et al., ICML 2025 | miniImageNet, Adam, 50 epochs (backbone 1e-5, classifier 1e-3), with random registers; its README says AdamW, 100 epochs, backbone 1e-6 | 16 learnable registers, learning rate 1e-3; steps unstated; not in the released code | Unstated in the paper. The released code keeps checkpoints by target test accuracy (target-tuned). | 4,000 (code, frozen features) / 15 / none in Table 1 | [REAP](https://github.com/shuaiyi308/REAP), no licence |
| ReCIT, Yi et al., ICML 2025 | miniImageNet, same group and codebase as REAP | Recipe unstated; not in the released code | Unstated in the paper. The released code keeps checkpoints by target test accuracy, and its README tests the one best on ISIC (target-tuned). | 4,000 (code) / 15 / none in Table 1 | [ReCIT](https://github.com/shuaiyi308/ReCIT) |
| NAPP, Kim et al., WACV 2026 | miniImageNet | Noise prompts and LayerNorms, about 0.02% of the parameters | Unstated | "follows Guo et al." / unstated / none | None found |
| SRasP, Li et al., TPAMI 2026 | Adversarial style perturbation on miniImageNet | In an appendix not in arXiv v1 | Unstated | 1,000 / 15 / 95% | None found |
| FMA, Zhou et al., ICCV 2025 | None. A second ViT is trained from scratch with the foundation model on each task. | 5-way code: learning rate 1e-8, so in effect frozen, with an LR head | λ set per dataset and shot | 600 / 15 / none printed | [FMA](https://github.com/NWPUZhoufei/FMA), Apache-2.0. The 5-way backbone is ViT-S/8; the all-way backbone is ViT-B/16. |
| Language Does Matter, Zhou et al., CVPR 2026 | PMF's or CD-CLS's | Plugged into PMF's and CD-CLS's fine-tuning | Unstated | unstated / unstated / none | Classification code not released |

## 5-way 5-shot

FT is fine-tuning on the support set; * is transductive. Patch is the ViT patch size behind the row, from the
paper's code when its text doesn't give it (see "Patch size and input"); ? means it couldn't be established.

| Method | Paper | Patch | FT | ChestX | ISIC | EuroSAT | CropDisease | Comparable |
|---|---|---|---|---|---|---|---|---|
| REAP | ICML 2025 | 16 | ✓ | 28.34 | **55.28** | 91.79 | 96.71 | Yes; target-tuned in its released code |
| AttnTemp | NeurIPS 2024 | 16 | ✓ | 28.03 | 54.91 | 90.82 | 96.66 | Yes; target-tuned |
| ReCIT | ICML 2025 | 16 | ✓ | 28.88 | 54.91 | 91.58 | 96.85 | Yes; target-tuned in its released code |
| DAMIM | AAAI 2025 | ? | ✓ | 27.82 | 54.86 | 91.18 | 96.34 | Probably (patch unstated); unstated |
| CD-CLS | NeurIPS 2024 | 16 | ✓ | 27.66 | 54.69 | 91.53 | 96.27 | Yes; target-tuned |
| NAPP | WACV 2026 | ? | ✓ | 28.16 | 53.28 | 90.41 | 96.30 | Probably (patch unstated); unstated |
| AttnTemp | NeurIPS 2024 | 16 | × | 27.72 ± 0.19 | 53.09 ± 0.18 | 90.13 ± 0.33 | 95.53 ± 0.22 | Yes; target-tuned |
| FLoR | CVPR 2024 | ? | ✓ | 27.02 | 53.06 | 90.75 | 96.47 | Probably (patch unstated); target-tuned in its released code |
| SRasP | TPAMI 2026 | ? | ✓ | 28.37 ± 0.33 | 52.98 ± 0.49 | 92.41 ± 0.34 | 97.06 ± 0.30 | Probably (patch unstated); unstated |
| REAP | ICML 2025 | 16 | × | 27.98 | 52.80 | 90.53 | 95.68 | Yes; target-tuned in its released code |
| ReCIT | ICML 2025 | 16 | × | 28.23 | 52.36 | 90.42 | 96.02 | Yes; target-tuned in its released code |
| StyleAdv-FT | CVPR 2023 | 16 | ✓ | 26.97 ± 0.33 | 51.23 ± 0.51 | 90.12 ± 0.33 | 95.99 ± 0.27 | Yes; target-tuned |
| DAMIM | AAAI 2025 | ? | × | 27.28 | 50.76 | 89.50 | 95.52 | Probably (patch unstated); unstated |
| CD-CLS | NeurIPS 2024 | 16 | × | 27.23 ± 0.18 | 50.46 ± 0.19 | 91.04 ± 0.29 | 95.68 ± 0.21 | Yes; target-tuned |
| PMF | CVPR 2022 | 16 | ✓ | 27.27 | 50.12 | 85.98 | 92.96 | Yes; target-tuned; its released test runs at 128 px |
| FLoR | CVPR 2024 | ? | × | 26.71 | 49.52 | 90.41 | 95.28 | Probably (patch unstated); unstated |
| SRasP | TPAMI 2026 | ? | × | 28.25 ± 0.33 | 49.44 ± 0.47 | 90.49 ± 0.34 | 96.05 ± 0.32 | Probably (patch unstated); unstated |
| StyleAdv | CVPR 2023 | 16 | × | 26.97 ± 0.33 | 47.73 ± 0.44 | 88.57 ± 0.34 | 94.85 ± 0.31 | Yes; target-tuned |
| CD-CLS + Language Does Matter | CVPR 2026 | 16 | ✓ | 29.18 | 57.81 | 94.25 | 98.26 | No: captioner, ChatGPT and a CLIP text encoder |
| REAP* | ICML 2025 | 16 | ✓ | 28.80 | 56.07 | 91.92 | 96.74 | No: transductive |
| CD-CLS* | NeurIPS 2024 | 16 | ✓ | 28.25 | 55.66 | 91.68 | 96.62 | No: transductive |
| ReCIT* | ICML 2025 | 16 | ✓ | 28.97 | 55.60 | 91.72 | 96.97 | No: transductive |
| DAMIM* | AAAI 2025 | ? | ✓ | 28.10 | 55.44 | 91.08 | 96.49 | No: transductive |
| AttnTemp* | NeurIPS 2024 | 16 | ✓ | 28.41 | 55.22 | 91.34 | 96.74 | No: transductive |
| PMF + Language Does Matter | CVPR 2026 | 16 | ✓ | 28.55 | 52.18 | 92.41 | 96.52 | No: as above |
| FMA† | ICCV 2025 | 8 | × | 26.11 | 51.19 | 92.79 | 97.26 | No: ViT-S/8, transductive |
| FMA | ICCV 2025 | 8 | × | 26.25 | 50.55 | 89.99 | 95.81 | No: ViT-S/8 |

Rows the papers above copy from sources not checked here (ChestX / ISIC / EuroSAT / CropDisease):
- MEM-FS+RDA* (✓, transductive; DINO ViT-S/8 in MEM-FS's code): 27.98 / 51.02 / 88.77 / 95.04.
- SDT (patch unknown: closed access, no code): 26.72 / 47.64 / 89.60 / 95.00.
- MEM-FS (DINO ViT-S/8 in its code): 26.67 / 47.38 / 86.49 / 93.74.
- MICM (ViT-S/16 trained from scratch, not DINO on ImageNet-1k): 27.11 / 46.85 / 90.08 / 94.61.

## 5-way 1-shot

| Method | Paper | Patch | FT | ChestX | ISIC | EuroSAT | CropDisease | Comparable |
|---|---|---|---|---|---|---|---|---|
| REAP | ICML 2025 | 16 | ✓ | 24.17 | **38.67** | 75.97 | 85.33 | Yes; target-tuned in its released code |
| ReCIT | ICML 2025 | 16 | ✓ | 23.84 | 38.48 | 75.23 | 85.92 | Yes; target-tuned in its released code |
| AttnTemp | NeurIPS 2024 | 16 | ✓ | 23.63 | 38.05 | 75.09 | 84.78 | Yes; target-tuned |
| REAP | ICML 2025 | 16 | × | 23.62 | 37.21 | 74.69 | 84.04 | Yes; target-tuned in its released code |
| SRasP | TPAMI 2026 | ? | ✓ | 23.89 ± 0.30 | 36.80 ± 0.46 | 77.16 ± 0.57 | 84.29 ± 0.55 | Probably (patch unstated); unstated |
| DAMIM | AAAI 2025 | ? | ✓ | 23.38 | 36.35 | 73.61 | 83.90 | Probably (patch unstated); unstated |
| SRasP | TPAMI 2026 | ? | × | 23.63 ± 0.33 | 35.68 ± 0.48 | 75.39 ± 0.59 | 85.38 ± 0.54 | Probably (patch unstated); unstated |
| CD-CLS | NeurIPS 2024 | 16 | ✓ | 23.39 ± 0.19 | 35.56 ± 0.17 | 74.97 ± 0.30 | 84.54 ± 0.23 | Yes; target-tuned |
| FLoR | CVPR 2024 | ? | ✓ | 23.26 | 35.49 | 73.09 | 83.55 | Probably (patch unstated); target-tuned in its released code |
| ReCIT | ICML 2025 | 16 | × | 23.27 | 35.13 | 74.56 | 84.76 | Yes; target-tuned in its released code |
| AttnTemp | NeurIPS 2024 | 16 | × | 23.19 | 34.92 | 74.35 | 84.02 | Yes; target-tuned |
| DAMIM | AAAI 2025 | ? | × | 22.97 | 34.66 | 72.87 | 82.34 | Probably (patch unstated); unstated |
| NAPP | WACV 2026 | ? | ✓ | 24.02 | 34.37 | 75.26 | 85.23 | Probably (patch unstated); unstated |
| CD-CLS | NeurIPS 2024 | 16 | × | 22.93 | 34.21 | 74.08 | 83.51 | Yes; target-tuned |
| FLoR | CVPR 2024 | ? | × | 22.78 | 34.20 | 72.39 | 81.81 | Probably (patch unstated); unstated |
| StyleAdv-FT | CVPR 2023 | 16 | ✓ | 22.92 ± 0.32 | 33.99 ± 0.46 | 74.93 ± 0.58 | 84.11 ± 0.57 | Yes; target-tuned |
| StyleAdv | CVPR 2023 | 16 | × | 22.92 ± 0.32 | 33.05 ± 0.44 | 72.15 ± 0.65 | 81.22 ± 0.61 | Yes; target-tuned |
| PMF (StyleAdv's re-run) | CVPR 2023 | ? | ✓ | 21.73 ± 0.30 | 30.36 ± 0.36 | 70.74 ± 0.63 | 80.79 ± 0.62 | Probably (patch unstated); how it was run is not described |
| AttnTemp* | NeurIPS 2024 | 16 | ✓ | 23.96 | 40.13 | 77.40 | 87.58 | No: transductive |
| REAP* | ICML 2025 | 16 | ✓ | 24.49 | 39.53 | 79.13 | 89.33 | No: transductive |
| ReCIT* | ICML 2025 | 16 | ✓ | 24.42 | 39.39 | 78.84 | 88.45 | No: transductive |
| CD-CLS + Language Does Matter | CVPR 2026 | 16 | ✓ | 24.87 | 38.21 | 81.66 | 87.19 | No: captioner, ChatGPT and a CLIP text encoder |
| DAMIM* | AAAI 2025 | ? | ✓ | 23.91 | 38.07 | 77.23 | 86.74 | No: transductive |
| CD-CLS* | NeurIPS 2024 | 16 | ✓ | 23.88 | 37.20 | 78.41 | 87.39 | No: transductive |
| PMF + Language Does Matter | CVPR 2026 | 16 | ✓ | 23.58 | 35.77 | 81.27 | 82.33 | No: as above |
| FMA† | ICCV 2025 | 8 | × | 23.12 | 35.02 | 82.38 | 91.36 | No: ViT-S/8, transductive |
| FMA | ICCV 2025 | 8 | × | 23.13 | 34.48 | 72.08 | 82.13 | No: ViT-S/8 |

PMF reports no 1-shot numbers itself; the 1-shot PMF row that later papers cite is StyleAdv's own re-run. Copied rows
not checked at their source (ChestX / ISIC / EuroSAT / CropDisease):
- MEM-FS+RDA* (DINO ViT-S/8): 23.85 / 37.07 / 75.91 / 83.74.
- SDT (patch unknown): 22.79 / 33.40 / 72.71 / 81.03.
- MEM-FS (DINO ViT-S/8): 22.76 / 32.97 / 68.11 / 81.11.

## Patch size and input

**Method.** Each paper's released code was read on 2026-10-29, at the commit in brackets. Of the ViT-S papers, only
CPLSR states the patch size in its text.

| Paper | Patch, input | Evidence |
|---|---|---|
| REAP | ViT-S/16, 224 px | `methods/backbone.py:14-16` builds `vit_small()` and loads `dino_deitsmall16_pretrain.pth`; test crop 224 (5ce30bc) |
| ReCIT | ViT-S/16, 224 px | REAP's codebase, `backbone.py:14,16` (d618452) |
| AttnTemp | ViT-S/16, 224 px | `methods/backbone.py:9,11` loads the 86,710,517-byte official `dino_deitsmall16_pretrain.pth`; `network_test.py:71` (31d4fd1) |
| CD-CLS | ViT-S/16, 224 px | `backbone.py:9,11`; `network_test.py:70` (6275229) |
| StyleAdv, StyleAdv-FT | ViT-S/16, 224 px | `methods/load_ViT_models.py:16,27`; `finetune_StyleAdv_ViT.py:193` (d74ba1c), code released in 2025 |
| PMF | ViT-S/16; BSCD-FSL test at 128 px by default | `models/__init__.py:70-77`; `test_bscdfsl.py:53` with `utils/args.py:42` (25bf65f) |
| FLoR, DAMIM, NAPP, SRasP | ViT-S, patch unstated | Each says it follows StyleAdv's (or PMF's) DINO ViT-S; no ViT code released |
| Language Does Matter | PMF's and CD-CLS's | "strictly follow the… protocols used in the original baselines"; no classification code |
| FMA | 5-way ViT-S/8; all-way ViT-B/16 | `main_traditional_setting.py` (patch 8) and `run.txt` (`dino_deitsmall8_pretrain.pth`); `run.txt` (`dino_vitbase16_pretrain.pth`) |
| MEM-FS (copied rows) | ViT-S/8, 224 px | `fs_test.py:256` builds `vit_small_patch8_224_dino` |
| CPLSR | ViT-S/16, 224 px | Stated in its §5.3 |
| TIR, Mind the Discriminability Trap | ViT-B/16 | Their papers and code |

**What changed.**
- **The number to beat stands.** REAP's 55.28 is ViT-S/16 at 224 px, like ours.
- **Only the copied MEM-FS rows move.** They are ViT-S/8, although later papers list them as "ViT-S".
- **Unstated patch sizes.** FLoR, DAMIM, NAPP and SRasP stay *probably* comparable.

## How the newer papers were found

**Search.** On 2026-10-29: the CVPR 2026, ICCV 2025 and WACV 2026 open-access listings; the arXiv API and OpenReview
search; and the papers citing StyleAdv, FLoR, AttnTemp, CD-CLS, DAMIM, REAP and ReCIT, through Semantic Scholar and
OpenAlex. Google Scholar and dblp were behind bot checks.

**Not ViT-S, for context (5-shot ISIC):**
- Source-free ViT-B/16 methods: TIR (CVPR 2026, CLIP) 56.73; "Mind the Discriminability Trap" (CVPR 2026, PE-Core)
  61.41, and with CLIP 56.14 ± 0.46.
- Other CLIP ViT-B/16 papers from the AttnTemp group report 54.7–56.4.

**Not read** (paywall, bot check or login):
- ICMR 2026, "Parameter-Efficient Adaptation with Proxy Anchors for CDFSL", which may use ViT-S;
- 2026 journal papers in KBS, Pattern Recognition (two), IJMLC, Neurocomputing, TCSVT, TIP and LNCS;
- three ICLR 2027 submissions.

**Left out after reading.** ResNet-10 papers (HAP, IDP, STR); a supervised ImageNet-21k ViT-S (WIPT); a frozen DINO
ViT-S without fine-tuning that is below the rows above (CPLSR: ISIC 47.99 ± 0.21); and papers on other protocols.

## FMA's all-way protocol (reference only)

These are FMA's ICCV 2025 Table 1 and Table 3, labelled "ViT-S, DINO".
- **Backbone.** FMA's code and released logs show they were run with DINO ViT-B/16; the baselines' backbone can't be
  checked.
- **Classes and test sets.** All classes at once: ISIC 7 (6,132 test images), ChestX 7 (25,157), EuroSAT 10 (16,200)
  and CropDisease 38 (32,612).
- **Runs.** Five fixed support draws.
- **Metric.** Plain accuracy.
- **Model selection.** The checkpoint is chosen every epoch on a labelled validation split (ISIC: 1,017 images).
- **Majority class.** On ISIC it is 66.8% of the test set, so predicting it every time beats every row. On ChestX it
  is 28.1%.

| Method | ISIC 1 | ISIC 5 | ChestX 1 | ChestX 5 | EuroSAT 1 | EuroSAT 5 | CropDisease 1 | CropDisease 5 |
|---|---|---|---|---|---|---|---|---|
| Majority class | 66.83 | 66.83 | 28.14 | 28.14 | 11.11 | 11.11 | 10.13 | 10.13 |
| Linear probing | 24.94 | 51.88 | 18.29 | 25.29 | 60.38 | 83.02 | 51.01 | 84.07 |
| LoRA | 24.44 | 50.29 | 18.29 | 25.35 | 60.08 | 83.09 | 52.81 | 84.07 |
| Full fine-tuning (Table 3, F-ViT) | 26.35 | 60.95 | 20.05 | 26.41 | 60.24 | 82.98 | 52.18 | 86.48 |
| FMA | 37.49 | 62.90 | 21.36 | 28.74 | 60.28 | 83.94 | 54.27 | 86.70 |

FMA's own five ISIC runs span 17.30–50.08 at 1 shot and 54.03–66.72 at 5 shots, from its released logs. No runs were
released for the other methods.

## Our own reference points (not entries)

- **Source.** The classifier check (`pilot/10_classifiers/results_classifiers/episodes.csv`).
- **Setup.** DINO ViT-S/16, frozen CLS token, logistic regression, 600 episodes, 15 queries.
  - ISIC is the HAM10000 images, which are BSCD-FSL's ISIC.
  - ChestX was drawn from our 12,000-image subset, not all 25,848.

| Start | ChestX 1 | ChestX 5 | ISIC 1 | ISIC 5 |
|---|---|---|---|---|
| ImageNet DINO only ("plain") | 23.04 | 26.73 | 33.88 | 49.81 |
| Healthy-vs-diseased plants, 6 seeds | — | — | 36.42 | 53.38 |

- **Plain.** Plain DINO with logistic regression, with no miniImageNet stage, is above StyleAdv's and FLoR's
  no-fine-tuning rows on ISIC 5-shot.
- **Plants.** The plant start reaches 53.38 frozen, above every published row without fine-tuning (AttnTemp 53.09). It
  can't be an entry, because PlantVillage is CropDisease.

## Sources

- PMF: arxiv.org/html/2204.07305v1 (Table 6); github.com/hushell/pmf_cvpr22.
- StyleAdv: ar5iv.labs.arxiv.org/html/2302.09309 (Table 1, appendix Table 4); github.com/lovelyqian/StyleAdv-CDFSL.
- FLoR: arxiv.org/html/2403.00567v2 (Table 6); github.com/Zoilsen/FLoR.
- AttnTemp: proceedings.neurips.cc, NeurIPS 2024 paper d2fe3a5711a6d488da9e9a78b84ee24c (Tables 3–5);
  github.com/Zoilsen/Attn_Temp_CDFSL.
- CD-CLS: proceedings.neurips.cc, NeurIPS 2024 paper 9b77f07301b1ef1fe810aae96c12cb7b (Tables 3–6);
  github.com/Zoilsen/CLS_Token_CDFSL.
- DAMIM: arxiv.org/html/2412.19101v1 (Tables 1–2), AAAI 2025 39(18):19305–19313.
- REAP: arxiv.org/html/2506.02843 (Table 1); github.com/shuaiyi308/REAP.
- ReCIT: arxiv.org/html/2506.03110 (Table 1); github.com/shuaiyi308/ReCIT.
- NAPP: openaccess.thecvf.com, WACV 2026, Kim et al. (Table 2).
- SRasP: arxiv.org/html/2603.05135 (Table II).
- Language Does Matter: openaccess.thecvf.com, CVPR 2026, Zhou et al. (Table 1).
- TIR: arxiv.org/html/2605.25799. "Mind the Discriminability Trap": arxiv.org/html/2603.13341.
- FMA: openaccess.thecvf.com, ICCV 2025, "Towards Effective Foundation Model Adaptation for Extreme Cross-Domain
  Few-Shot Learning", main paper (Tables 1–3, 8) and supplementary (Tables 1–2, 8–9); github.com/NWPUZhoufei/FMA (code,
  split files and logs).
- BSCD-FSL: github.com/IBM/cdfsl-benchmark (datasets, CropDisease's `dataset/train`, test transform).
