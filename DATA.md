# Data

No datasets, features or model weights are in this repository, since each dataset comes with its own terms and most of
them are large. The download jobs in `longleaf/` fetch almost everything into `data/<name>/` on the cluster, and each
job's header says what it fetches and from where. This file lists every dataset and network that the code uses, with
the job that gets it, the folder it goes in and its license where we recorded one. Where the tables say "see source",
we did not record the terms, so please check them at the source before you use or share the images, since several of
these datasets allow only non-commercial use.

## Before you start

Not only do most datasets come from their own download job, but several chains also read datasets that another chain
downloads, without a dependency between the two. We therefore run the download and `prepare` jobs listed below before
any experiment that needs them. CropDisease and the ImageNet images behind miniImageNet come from Kaggle, which needs an
API token in `~/.kaggle`, and for ImageNet you also need to accept the challenge's rules on kaggle.com.

A few items have no job at all, so they need to be put in place by hand.

- COIL-100's 7,200 images (`obj*__*.png`, from Columbia's CAVE lab) go in `data/coil100/coil-100/`.
- The HAM10000 lesion masks of Tschandl et al. (Harvard Dataverse, file 3838943) go in `data/ham10000_seg/`.
- The PanDerm checkpoint goes in `data/panderm/`, and its code (`github.com/SiyuanYan1/PanDerm`) goes in
  `third_party/PanDerm/`.
- The torchvision ResNet-50 weights and three timm weights, which the networks table below lists, go in `.cache/`.
- `data/fruit256crop/attention.npy` comes from the `attention` step of `e5_fruit_crop.py`, which we ran on a GPU
  before `crop_submit.sh`.
- The full DINO ViT-S/16 checkpoint with its head comes from the `fetch` step of `e8_unlabeled_skin.py`.

## Sources

| Dataset | Folder | Fetched by | License |
|---|---|---|---|
| PlantVillage, segmented, 38 classes | `data/plantvillage/` | `longleaf/1_screen/screen/get_data.sbatch` (GitHub `spMohanty/PlantVillage-Dataset`) | see source |
| Food-101, four training shards | `data/food101/` | the same job (Hugging Face `ethz/food101`) | see source |
| DTD | `data/dtd/` | the same job (Oxford VGG) | see source |
| NCT-CRC-HE-100K | `data/nct/` | the same job (Zenodo 1214456) | see source |
| COIL-100 | `data/coil100/coil-100/` | by hand | see source |
| VisA | `data/visa/` | `longleaf/5_good_sources/abnormality_sources/prepare.sbatch` (Amazon S3, `amazon-visual-anomaly`) | CC BY 4.0 |
| FruitNet | `data/fruitnet/` | the same job (Mendeley Data `b6fftwbr2v`, version 3) | CC BY 4.0 |
| MatsyaDx-BD fish photos | `data/matsyadx/` | `longleaf/5_good_sources/lesion_like_sources/fish.sbatch` (Mendeley Data `sxkynv9t7n`, version 2; needs `7z`) | CC BY 4.0 |
| Leaf images of Chouhan et al. | `data/chouhan/` | `longleaf/5_good_sources/second_leaf_dataset/leaf.sbatch` (Mendeley Data `hb74ynkjcn`, version 5) | CC BY 4.0 |
| miniImageNet, 64 training classes of ILSVRC 2012 | `data/imagenet/` | `longleaf/16_adaptation/reap/get_minimagenet.sbatch` (Kaggle `imagenet-object-localization-challenge`, with the split from GitHub `twitter/meta-learning-lstm`) | ImageNet's non-commercial terms |

## Targets

| Dataset | Folder | Fetched by | License |
|---|---|---|---|
| HAM10000, the ISIC 2018 Task 3 training set | `data/ham/` | `longleaf/4_fine_tuning/pilot_finetune/prepare.sbatch` (the ISIC challenge's S3 bucket) | CC BY-NC 4.0 |
| ISIC 2018, the Task 3 test set and the Task 1 and 2 images and masks | `data/isic2018/` | `longleaf/2_is_the_gain_real/credibility/get_isic.sbatch`, and `longleaf/3_what_carries_the_gain/where_it_looks/masks.sbatch` for the Task 1 masks | CC BY-NC |
| HAM10000 lesion masks | `data/ham10000_seg/` | by hand | see source |
| DDR, diabetic retinopathy grades | `data/ddr/` | `longleaf/1_screen/screen/get_data.sbatch` (Hugging Face mirror `ctmedtech/DDR-dataset`) | CC BY 4.0 |
| ChestX-ray14 | `data/cxr/` | the same job, or `get_cxr.sbatch` next to it, which retries (Hugging Face mirror `alkzar90/NIH-Chest-X-ray-dataset`) | see source |
| BCN20000 | `data/bcn20000/` | `longleaf/2_is_the_gain_real/confirmatory_bcn20000/prepare.sbatch` (ISIC Archive collection 249) | CC BY-NC |
| PAD-UFES-20 | `data/pad_ufes20/` | `longleaf/6_other_targets/other_lesion_targets/prepare.sbatch` (Mendeley Data `zr7vgbcyr2`) | CC BY 4.0 |
| HyperKvasir, 6 classes | `data/hyperkvasir6/` | the same job (OSF `mh9sj`) | CC BY 4.0 |
| BUSI breast ultrasound, curated | `data/busi_curated/` | the same job (Zenodo 19047974) | CC BY 4.0 |
| HIBA | `data/hiba_derm/` | `longleaf/6_other_targets/third_skin_dataset/prepare.sbatch` (ISIC Archive collection 175) | CC BY |
| HAM10000 body sites | `data/ham_sites/` | `longleaf/6_other_targets/task_by_domain/prepare.sbatch` (ISIC Archive collection 212) | see source |
| MVTec AD | `data/mvtec_ad/` | the same job (Hugging Face mirror `foersben/mvtec-ad`) | CC BY-NC-SA 4.0 |
| Oxford-IIIT Pets | `data/oxford_pets/` | the same job (Oxford VGG) | CC BY-SA 4.0 |
| PlantDoc | `data/plantdoc/` | the same job (GitHub `pratikkayal/PlantDoc-Dataset`) | CC BY 4.0 |
| EuroSAT, RGB | `data/eurosat/` | `longleaf/16_adaptation/adaptation/get_data.sbatch` (Zenodo 7711810) | see source |
| CropDisease, BSCD-FSL's copy of PlantVillage | `data/cropdisease/` | `longleaf/16_adaptation/adaptation/get_cropdisease.sbatch` (Kaggle `saroz014/plant-disease`) | see source |
| CUB-200-2011, for development only | `data/cub/` | `longleaf/16_adaptation/adaptation/get_data.sbatch` (CaltechDATA) | see source |
| Places365 validation set, for development only | `data/places365/` | the same job (MIT CSAIL) | see source |

PAD-UFES-20 is a target in the paper's experiments, but in the benchmark we only used it for development. "ChestX"
also means two different sets of images. The screen and the classifier test use the screen's cache, which is capped by
patient at 12,000 images, while the benchmark uses all 25,848 single-label images.

## Built from other datasets

Several folders are copies or variants of the datasets above, and the job that builds each one runs after its
dataset's download.

- `visa256`, `visa256crop`, `fruit256`, `fruit256crop`, `fish256`, `fish256crop`, `leaf256` and `leaf256crop` are
  letterboxed copies and crops to the object, made by the crop jobs in `longleaf/5_good_sources/`.
- `coil100_blotch` holds COIL-100 copies with painted blotches, made by
  `longleaf/5_good_sources/lesion_like_sources/blotch.sbatch`.
- `synth` holds synthetic defects on Food-101 photos, dead-leaves images and unlabeled HAM10000 images, made by
  `longleaf/5_good_sources/synthetic_defects/prepare.sbatch`.
- The synthetic lesions and masks for synthetic-pair training go to `pilot/out_s45/synth` (healthy leaves and COIL-100
  views) and `pilot/out_s46/synth` (COIL-100 views alone), made by the `make.sbatch` jobs of `longleaf/15_pointing/`
  and `longleaf/16_adaptation/`.
- The ISIC Archive lesion IDs of the ISIC 2018 test images go to `pilot/out_s40/isic_lesions.csv`, made by
  `longleaf/10_classifiers/classifiers/lesions.sbatch`, which we submitted by hand. Without it, the bootstrap
  resamples images instead of lesions.
- The pointing experiment also reads lesion masks and scores from `pilot/out_s41`, which an earlier robust-PCA test
  wrote. That test's code is not in this tree, but it is in the git history under the tag `archive/run-roadmap-1-2`.

## Networks

| Network | Where the code gets it | License |
|---|---|---|
| Supervised ResNet-50, torchvision `IMAGENET1K_V1` | by hand, as `.cache/torch/hub/checkpoints/resnet50-0676ba61.pth` | see source |
| DINO ResNet-50 and ViT-S/16 | `longleaf/1_screen/screen/get_data.sbatch`, into `data/dino/` | Apache 2.0 |
| DINO ViT-B/16 | `longleaf/2_is_the_gain_real/second_dino/submit.sh`, on the login node | Apache 2.0 |
| Supervised ViT-S/16, timm `deit_small_patch16_224` | by hand, into `.cache/huggingface` | see source |
| CLIP ViT-B/16, timm `vit_base_patch16_clip_224.openai` | by hand, into `.cache/huggingface` | MIT |
| DINOv2 ViT-S/14, timm `vit_small_patch14_dinov2.lvd142m` | by hand, into `.cache/huggingface` | Apache 2.0 |
| DINOv2 ViT-B/14 and ViT-L/14, from timm | `longleaf/7_stronger_networks/stronger_networks/fetch.sbatch` | Apache 2.0 |
| CLIP ViT-L/14, timm `vit_large_patch14_clip_quickgelu_224.openai` | the same job | MIT |
| MONET, Hugging Face `suinleelab/monet` | the same job | CC BY-NC-SA 4.0 |
| DINOv3 ViT-L/16, timm `vit_large_patch16_dinov3.lvd1689m` | `longleaf/12_stronger_backbones/backbones/fetch.sbatch`, run on its own with `E12_ALLOW_DOWNLOAD=1` | DINOv3 License |
| PanDerm | by hand, into `data/panderm/` and `third_party/PanDerm/` | CC BY-NC-ND 4.0 |

The DINOv3 License asks publications to acknowledge DINOv3. The GPU jobs run offline (`HF_HUB_OFFLINE=1`), so every
network has to be in place before the jobs that use it start. REAP's code is not a network, but
`pilot/16_adaptation/e16_reap.py` needs it, and it has no license, so we do not include it. Clone
`github.com/shuaiyi308/REAP` at commit `5ce30bc` into `external/REAP` instead.

## Sources that can change

A later download may not match ours, since PlantVillage and PlantDoc are shallow clones of their default branch, the
miniImageNet split file comes from the `master` branch, and the Hugging Face downloads pin no revision. DDR,
ChestX-ray14 and MVTec AD also come from unofficial mirrors rather than from their authors. Food-101 needs the screen's
job in particular, since the code reads every shard that is present, and the first pilot's `download.sh` fetches only
two of the four.
