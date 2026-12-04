# Leaves to Lesions

The code behind our paper *Leaves to Lesions: Does Sharing Visual Properties Predict Transfer?* by Derek Lin, Dhruv
Dudhat, Qihao Bu and Suabcua Lee.

Medical images are scarce and costly to label, while images from domains such as plant disease are plentiful. Skin
lesions and leaf spots share many visual cues, such as dark specks, ragged borders and rings, so we test whether these
shared properties predict when intermediate training on one domain helps a medical target learn from a few labels.

## Layout

| Folder | What it holds |
|---|---|
| `experiments/` | One folder per question in the paper, with the scripts that answer it |
| `common/` | Code that every experiment shares, such as image loading, the networks, the few-shot classifiers and the bootstrap |
| `figures/` | The script that draws the paper's figures, and the figures |

`DATA.md` lists every dataset and network that the code uses, where to get it and its license.

## The experiments

| Folder | Question |
|---|---|
| `screen/` | Does sharing low-level visual properties predict transfer? |
| `is_the_gain_real/` | Is the one gain real? |
| `what_carries_the_gain/` | What carries the gain, the shared properties or something else? |
| `fine_tuning/` | Does it still matter once the network is fine-tuned or labels are plentiful? |
| `good_sources/` | What makes a good source? |
| `other_targets/` | Does it reach other targets? |
| `stronger_networks/` | Does it still matter for stronger networks? |
| `stronger_backbones/` | Does the plant gain hold for stronger backbones at their own training resolution? |
| `unlabeled_images/` | Are unlabeled images of the target a better use of effort? |
| `reweighting/` | Does plant training add information, or reweight what the network already has? |
| `classifiers/` | Do better few-shot classifiers change the results, and is any ISIC 2018 test lesion also in HAM10000? |
| `synthetic_lesions/` | Can synthetic lesions and matched pairs sharpen the abnormality signal, with no skin images in training? |
| `benchmark/` | Does a synthetic-lesion start still help after adaptation on BSCD-FSL, and how does it compare with published results? |
| `lesion_intervals/` | How wide are the ISIC 2018 intervals when they resample lesions instead of images? |

## Running the code

We ran everything with Python 3.12 and PyTorch 2.6 (CUDA 11.8) on NVIDIA GPUs.

1. Install the packages with `pip install -r requirements.txt`.
2. Put the datasets in `data/`, as `DATA.md` lists.
3. Run each script from the project root, as `python experiments/<folder>/<script>.py <step>`. The docstring at the
   top of each script lists its steps in order, with their options and what each one writes. Start with
   `screen/source_screen.py` and then `is_the_gain_real/credibility_checks.py`, since the other experiments reuse the
   networks and image caches that these two save.
4. Everything the scripts write goes under `outputs/`, and `python figures/make_figures.py` draws the paper's figures
   from those tables.
