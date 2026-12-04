# Data

No datasets, features or model weights are in this repository. Put each dataset in the folder listed below. Where a
license says "see source", we did not record the terms, so please check them at the source, since several of these
datasets allow only non-commercial use. CropDisease and the ImageNet images behind miniImageNet come from Kaggle, which
needs an API token in `~/.kaggle`, and for ImageNet you also need to accept the challenge's rules on kaggle.com.

## Sources

| Dataset | Folder | Source | License |
|---|---|---|---|
| PlantVillage, segmented, 38 classes | `data/plantvillage/` | GitHub `spMohanty/PlantVillage-Dataset` | see source |
| Food-101, all four training shards | `data/food101/` | Hugging Face `ethz/food101` | see source |
| DTD | `data/dtd/` | Oxford VGG | see source |
| NCT-CRC-HE-100K | `data/nct/` | Zenodo 1214456 | see source |
| COIL-100, the 7,200 `obj*__*.png` images | `data/coil100/coil-100/` | Columbia's CAVE lab | see source |
| VisA | `data/visa/` | Amazon S3, `amazon-visual-anomaly` | CC BY 4.0 |
| FruitNet | `data/fruitnet/` | Mendeley Data `b6fftwbr2v`, version 3 | CC BY 4.0 |
| MatsyaDx-BD fish photos | `data/matsyadx/` | Mendeley Data `sxkynv9t7n`, version 2 | CC BY 4.0 |
| Leaf images of Chouhan et al. | `data/chouhan/` | Mendeley Data `hb74ynkjcn`, version 5 | CC BY 4.0 |
| miniImageNet, 64 training classes of ILSVRC 2012 | `data/imagenet/` | Kaggle `imagenet-object-localization-challenge`, with the split from GitHub `twitter/meta-learning-lstm` | ImageNet's non-commercial terms |

## Targets

| Dataset | Folder | Source | License |
|---|---|---|---|
| HAM10000, the ISIC 2018 Task 3 training set | `data/ham/` | the ISIC 2018 challenge | CC BY-NC 4.0 |
| ISIC 2018, the Task 3 test set and the Task 1 and 2 images and masks | `data/isic2018/` | the ISIC 2018 challenge | CC BY-NC |
| HAM10000 lesion masks of Tschandl et al. | `data/ham10000_seg/` | Harvard Dataverse, file 3838943 | see source |
| DDR, diabetic retinopathy grades | `data/ddr/` | Hugging Face mirror `ctmedtech/DDR-dataset` | CC BY 4.0 |
| ChestX-ray14 | `data/cxr/` | Hugging Face mirror `alkzar90/NIH-Chest-X-ray-dataset` | see source |
| BCN20000 | `data/bcn20000/` | ISIC Archive collection 249 | CC BY-NC |
| PAD-UFES-20 | `data/pad_ufes20/` | Mendeley Data `zr7vgbcyr2` | CC BY 4.0 |
| HyperKvasir, 6 classes | `data/hyperkvasir6/` | OSF `mh9sj` | CC BY 4.0 |
| BUSI breast ultrasound, curated | `data/busi_curated/` | Zenodo 19047974 | CC BY 4.0 |
| HIBA | `data/hiba_derm/` | ISIC Archive collection 175 | CC BY |
| HAM10000 body sites | `data/ham_sites/` | ISIC Archive collection 212 | see source |
| MVTec AD | `data/mvtec_ad/` | Hugging Face mirror `foersben/mvtec-ad` | CC BY-NC-SA 4.0 |
| Oxford-IIIT Pets | `data/oxford_pets/` | Oxford VGG | CC BY-SA 4.0 |
| PlantDoc | `data/plantdoc/` | GitHub `pratikkayal/PlantDoc-Dataset` | CC BY 4.0 |
| EuroSAT, RGB | `data/eurosat/` | Zenodo 7711810 | see source |
| CropDisease, BSCD-FSL's copy of PlantVillage | `data/cropdisease/` | Kaggle `saroz014/plant-disease` | see source |
| CUB-200-2011, for development only | `data/cub/` | CaltechDATA | see source |
| Places365 validation set, for development only | `data/places365/` | MIT CSAIL | see source |

PAD-UFES-20 is a target in the paper's experiments, but in the benchmark we only used it for development. "ChestX"
also means two different sets of images. The screen and the classifier test use the screen's cache, which is capped by
patient at 12,000 images, while the benchmark uses all 25,848 single-label images.

## Built from other datasets

- `visa256`, `visa256crop`, `fruit256`, `fruit256crop`, `fish256`, `fish256crop`, `leaf256` and `leaf256crop` are
  letterboxed copies and crops to the object, made by the scripts in `experiments/good_sources/`.
  `data/fruit256crop/attention.npy` comes from the `attention` step of `fruit_crop.py`, run on a GPU before its `crop`
  step.
- `coil100_blotch` holds COIL-100 copies with painted blotches, made by the `blotch` step of `lesion_like_sources.py`.
- `synth` holds synthetic defects on Food-101 photos, dead-leaves images and unlabeled HAM10000 images, made by the
  `prepare` step of `synthetic_defects.py`.
- The synthetic lesions and masks for synthetic-pair training go to `outputs/synthetic_lesions/synth` and
  `outputs/benchmark/synth`, made by the `make` steps of `synthetic_lesions.py` and `benchmark.py`.
- The ISIC Archive lesion IDs of the ISIC 2018 test images go to `outputs/classifiers/isic_lesions.csv`, made by the
  `lesions` step of `classifiers.py` with `E10_ALLOW_DOWNLOAD=1`. Without them, the bootstrap resamples images instead
  of lesions.
- One step of `synthetic_lesions.py` reads lesion masks and scores from `outputs/robust_pca`, which an earlier
  robust-PCA test wrote. That test's code is not included.

## Networks

| Network | Source | License |
|---|---|---|
| Supervised ResNet-50, torchvision `IMAGENET1K_V1` | torchvision, on first use | see source |
| DINO ResNet-50, ViT-S/16 and ViT-B/16 | the DINO release at `dl.fbaipublicfiles.com/dino`, into `data/dino/` | Apache 2.0 |
| The full DINO ViT-S/16 checkpoint with its head | the `fetch` step of `unlabeled_skin.py` | Apache 2.0 |
| Supervised ViT-S/16, timm `deit_small_patch16_224` | timm, on first use | see source |
| CLIP ViT-B/16, timm `vit_base_patch16_clip_224.openai` | timm, on first use | MIT |
| DINOv2 ViT-S/14, ViT-B/14 and ViT-L/14 | timm, on first use | Apache 2.0 |
| CLIP ViT-L/14, timm `vit_large_patch14_clip_quickgelu_224.openai` | timm, on first use | MIT |
| MONET, Hugging Face `suinleelab/monet` | Hugging Face, on first use | CC BY-NC-SA 4.0 |
| DINOv3 ViT-L/16, timm `vit_large_patch16_dinov3.lvd1689m` | the `fetch` step of `stronger_backbones.py`, with `E12_ALLOW_DOWNLOAD=1` | DINOv3 License |
| PanDerm | its checkpoint into `data/panderm/`, and its code (`github.com/SiyuanYan1/PanDerm`) into `third_party/PanDerm/` | CC BY-NC-ND 4.0 |

The DINOv3 License asks publications to acknowledge DINOv3. REAP's code is not a network, but
`experiments/benchmark/reap_test.py` needs it, and it has no license, so we do not include it. Clone
`github.com/shuaiyi308/REAP` at commit `5ce30bc` into `external/REAP` instead.

## Sources that can change

A later download may not match ours, since PlantVillage and PlantDoc come from the default branch of their
repositories, the miniImageNet split file comes from the `master` branch, and the Hugging Face downloads pin no
revision. DDR, ChestX-ray14 and MVTec AD also come from unofficial mirrors rather than from their authors. The code reads
every Food-101 shard that is present, and the first pilot's `experiments/screen/download.sh` fetches only two of the
four, so fetch all four for the screen.
