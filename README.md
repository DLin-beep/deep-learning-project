# Leaves to Lesions

This repository holds the code behind our paper *Leaves to Lesions: Does Sharing Visual Properties Predict Transfer?*
by Derek Lin, Dhruv Dudhat, Qihao Bu and Suabcua Lee. `METHOD.md` explains our method, and `DATA.md` lists every
dataset and network that the code uses, with where it comes from and where it goes.

Medical images are scarce and costly to label, while images from domains such as plant disease are plentiful. Skin
lesions and leaf spots share many visual cues, such as dark specks, ragged borders and rings, so we test whether these
shared properties predict when intermediate training on one domain helps a medical target learn from a few labels.
We find that they do not. Across four sources, four ImageNet-pretrained backbones and three targets, attribute
distance predicts none of the gains, and almost no source helps. The one gain that holds, plant disease on skin
lesions, comes from the task of telling healthy from diseased on a whole object, and synthetic lesions pasted onto
healthy leaves and everyday objects work as well as real disease. The paper reports the numbers and the checks behind
each claim.

## Layout

| Folder | What it holds |
|---|---|
| `common/` | Code that every experiment shares, such as image caches, backbones and their readouts, feature extraction, grouped splits, few-shot heads, evaluation, the hierarchical bootstrap and BSCD-FSL episodes |
| `archive/paper-v1/` | The paper's nine experiments, one folder per question |
| `pilot/` | The five experiments that followed |
| `longleaf/` | The SLURM job scripts, one folder per job chain, each with a `submit.sh` |
| `figures/` | The script that draws the paper's four figures from the result tables, and the figures |
| `docs/` | The BSCD-FSL leaderboard that the benchmark code compares against |

### The experiments

| Folder | Question |
|---|---|
| `archive/paper-v1/1_screen/` | Does sharing low-level visual properties predict transfer? |
| `archive/paper-v1/2_is_the_gain_real/` | Is the one gain real? |
| `archive/paper-v1/3_what_carries_the_gain/` | What carries the gain, the shared properties or something else? |
| `archive/paper-v1/4_fine_tuning/` | Does it still matter once the network is fine-tuned or labels are plentiful? |
| `archive/paper-v1/5_good_sources/` | What makes a good source? |
| `archive/paper-v1/6_other_targets/` | Does it reach other targets? |
| `archive/paper-v1/7_stronger_networks/` | Does it still matter for stronger networks? |
| `archive/paper-v1/8_unlabeled_images/` | Are unlabeled images of the target a better use of effort? |
| `archive/paper-v1/9_reweighting/` | Does plant training add information, or reweight what the network already has? |
| `pilot/10_classifiers/` | Do better few-shot classifiers change the results, and is any ISIC 2018 test lesion also in HAM10000? |
| `pilot/12_stronger_backbones/` | Does the plant gain hold for stronger backbones at their own training resolution? |
| `pilot/15_pointing/` | Can synthetic lesions and matched pairs sharpen the abnormality signal, with no skin images in training? |
| `pilot/16_adaptation/` | Does a synthetic-lesion start still help after adaptation on BSCD-FSL, and how does it compare with published results? |
| `pilot/17_lesion_intervals/` | How wide are the ISIC 2018 intervals when they resample lesions instead of images? |

Each experiment's scripts are named `eN_*.py`, and the docstring at the top of each one says what it tests. Every
script imports the shared code in `common/`, and the paper's scripts also import one another by name, since each of
them puts all nine folders on Python's path.

## Running the experiments

We ran everything on UNC's Longleaf cluster, with SLURM, Python 3.12.4 and PyTorch 2.6.0 (CUDA 11.8) on V100, A100,
L40 and L40S GPUs. The job scripts assume that setup, so on another cluster you will need to change the `--partition`
and `--qos` lines of the `.sbatch` files and the `module load` line in `longleaf/env.sh`.

1. **Copy the code to the cluster** and work from the project root, since every job runs from there and writes its
   log to `logs/`. From a local clone, `bash longleaf/sync_code.sh user@host:/path/to/project` copies the committed
   code and records its commit in `CODE_VERSION`.
2. **Set up the environment** once with `bash longleaf/setup_env.sh`, which builds `.venv/` from
   `longleaf/requirements.txt`. The GPU jobs run offline (`HF_HUB_OFFLINE=1`), so the weights must be in place before
   they start. `longleaf/env.sh`, which every job sources, expects the torchvision ImageNet ResNet-50 weights in
   `.cache/torch/hub/checkpoints/`, and the timm and Hugging Face weights go into `.cache/huggingface`, fetched on a
   login node. `DATA.md` lists which job fetches which weights and which ones you fetch by hand.
3. **Download the data.** No datasets, weights or features are in this repository. The download jobs fetch them into
   `data/<name>/` and mark each finished dataset with a `.done` file, and each job's header says what it fetches and
   from where. Most of the screen's data, for example, comes from `sbatch longleaf/1_screen/screen/get_data.sbatch`
   (PlantVillage, Food-101, DTD, NCT-CRC-HE-100K, DDR, ChestX-ray14 and the DINO weights), while HAM10000 comes from
   the fine-tuning chain's `prepare.sbatch`. `DATA.md` lists every dataset with the job that fetches it, and the few
   that you put in place by hand, such as COIL-100.
4. **Submit a chain** with `bash longleaf/<experiment>/<chain>/submit.sh`, such as
   `bash longleaf/1_screen/screen/submit.sh`. Each `submit.sh` links its jobs with `afterok` dependencies and prints
   their job IDs. Many chains also have a `smoke.sbatch`, or a quick mode such as `E16_QUICK=1`, which is worth running
   first. Twelve scripts in `archive/paper-v1/` have no job script, because we ran them by hand. They are the first two
   pilots, `e1_pilot.py` and `e1_pilot2.py` (with `1_screen/download.sh`), and ten smaller checks, which are
   `e2_almost_surely.py`, `e2_bad_set.py`, `e3_controls_other_targets.py`, `e3_edge_control.py`, `e3_edge_summary.py`,
   `e3_leace_vits.py`, `e3_leace50_vits.py`, `e3_object_control.py`, `e3_object_summary.py` and
   `e4_finetune_disease2.py`. Run them from the project root in a job of your own.
5. **Collect the tables.** Each run writes its features, checkpoints and tables to its own folder under `pilot/` on
   the cluster, numbered by the stage in which we ran it, such as `pilot/out_s13`. The scripts in `pilot/` also save
   a manifest next to every output, with the commit, the configuration, the package versions and the SLURM job.
   `bash longleaf/fetch_results.sh user@host:/path/to/project` copies the tables, without features or checkpoints,
   into a `results_*/` folder next to each experiment's scripts, and its list of folders shows which output folder
   belongs to which experiment. `figures/make_figures.py` then draws the paper's four figures from these tables.

If a job fails, SLURM cancels the jobs that depend on it, and they show `CANCELLED` with the reason `Dependency`.
Fix the cause and resubmit from that step, since many steps skip the work they have already finished.

## Data, models and licenses

- `DATA.md` lists every dataset and network, with the job that fetches it, the folder it goes in and its license
  where we recorded one.
- The datasets are not redistributed here, and each one comes with its own terms. CropDisease and the ImageNet images
  behind miniImageNet come from Kaggle, which needs an API token in `~/.kaggle` and, for ImageNet, accepting the
  challenge's rules.
- PanDerm's checkpoint is under CC BY-NC-ND 4.0. Its code goes in `third_party/PanDerm/` and the checkpoint in
  `data/panderm/`.
- DINOv3 is used under the DINOv3 License.
- REAP (Yi et al., ICML 2025) has no license, so its code is not included. `pilot/16_adaptation/e16_reap.py` expects a
  clone of `github.com/shuaiyi308/REAP` at commit `5ce30bc` in `external/REAP`.

## Citation

```bibtex
@misc{lin2026leaves,
  title  = {Leaves to Lesions: Does Sharing Visual Properties Predict Transfer?},
  author = {Lin, Derek and Dudhat, Dhruv and Bu, Qihao and Lee, Suabcua},
  year   = {2026},
  note   = {Preprint}
}
```
