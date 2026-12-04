"""REAP's source stage, started from plain and from ours, then REAP's frozen prototype test on BSCD-FSL's targets.

This is the final grid's fourth method. REAP (Yi et al., ICML 2025) is
github.com/shuaiyi308/REAP at 5ce30bc, cloned into external/REAP on Longleaf. It has no licence, so it stays outside
this repository. This file imports it and changes none of its files.
Steps (SLURM jobs in longleaf/16_adaptation/reap/):
  data                 miniImageNet's 64 training classes, 600 ILSVRC 2012 images each (Ravi and Larochelle's split,
                       picked as mini-imagenet-tools picks them), and the four targets' pools as protocol A reads them,
                       in REAP's file-list format -> reap/miniImagenet/base.json, reap/targets/<target>.json (CPU)
  train --task i       network i (0 plain, 1-6 ours) loaded into REAP's ViT, then REAP's train() as its README's command
                       sets it up, without its per-epoch target tests. The last epoch is kept (GPU).
  test --task i        the last epoch's features of every target with REAP's test transform, then REAP's prototype
                       classifier on 4,000 episodes per target and shot, the same episodes for every start (GPU)
  summary              -> reap/reap.csv: each start's accuracy, ours - plain, and REAP's published row (CPU)
E16_QUICK=1 runs a smoke test into pilot/out_s46/quick/reap. CUB stands in for miniImageNet (64 classes x 30 images, one
epoch), and each target keeps 20 images a class for 10 episodes.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e16_adaptation as A16    # noqa: E402  (OUT, NETS, table, interval_a, manifest, leaderboard_rows, ...)

P, S1 = A16.P, A16.S1
QUICK = A16.QUICK
OUT = A16.OUT / "reap"
REAP_DIR, REAP_COMMIT = P.ROOT / "external" / "REAP", "5ce30bc"
IMAGENET = P.DATA / "imagenet"                  # Kaggle's ILSVRC CLS-LOC (the 64 classes kept) and the split's file
N_TEST = 10 if QUICK else 4000                  # REAP's network_test.py: iter_num = 4000
README_ARGS = ["--stage", "pretrain", "--name", "REAP", "--model", "VIT_S", "--save_freq", "1", "--stop_epoch",
               "1" if QUICK else "100", "--optimizer", "adamW", "--decay", "0.01", "--n_shot", "5", "--train_aug"]


class _NoWriter:
    """A no-op stand-in for tensorboardX's SummaryWriter, which REAP's BaselineTrain logs its loss to."""

    def __init__(self, *args, **kwargs):
        pass

    def add_scalar(self, *args, **kwargs):
        pass


def reap():
    """REAP's modules from its clone, after checking the commit and that nothing in it changed. tensorboardX and h5py
    aren't in the project's environment and aren't needed (a loss log, and network_test's feature files), so
    stand-ins take their names."""
    git = lambda *a: subprocess.run(["git", "-C", str(REAP_DIR), *a], capture_output=True, text=True, check=True).stdout
    assert git("rev-parse", "HEAD").startswith(REAP_COMMIT), "external/REAP is not at " + REAP_COMMIT
    assert not git("status", "--porcelain", "--untracked-files=no").strip(), "external/REAP has local changes"
    sys.modules.setdefault("tensorboardX", types.SimpleNamespace(SummaryWriter=_NoWriter))
    sys.modules.setdefault("h5py", types.ModuleType("h5py"))
    sys.dont_write_bytecode = True             # no __pycache__ in the clone
    sys.path.insert(0, str(REAP_DIR))
    import network_train, options                                     # noqa: E401
    from methods import visiontransformer as vits
    from methods.baselinetrain import BaselineTrain
    from methods.protonet import ProtoNet
    from data.datamgr import SimpleDataManager, TransformLoader
    from data.dataset import SimpleDataset
    return types.SimpleNamespace(network_train=network_train, options=options, vits=vits, BaselineTrain=BaselineTrain,
                                 ProtoNet=ProtoNet, SimpleDataManager=SimpleDataManager,
                                 TransformLoader=TransformLoader, SimpleDataset=SimpleDataset)


def reap_params(R, c):
    """REAP's options, parsed from its README's training command, with our paths. Its default milestones (the int
    9999) make PyTorch's MultiStepLR raise a TypeError, so they become [9999], which keeps the default's meaning (no
    decay)."""
    argv, sys.argv = sys.argv, ["network_train.py"] + README_ARGS
    try:
        params = R.options.parse_args("train")
    finally:
        sys.argv = argv
    if isinstance(params.milestones, int):
        params.milestones = [params.milestones]
    params.eval_datasets = ["ave"]             # its per-epoch target test is a stub (train)
    params.name = str(OUT / c / "train")       # REAP's log goes to <name>.txt
    params.checkpoint_dir = str(OUT / c / "checkpoints")
    params.tf_dir = str(OUT / c / "log")
    return params


def reap_seed(seed=0):
    """network_train.py's and network_test.py's seed block."""
    random.seed(seed)
    os.environ["PYTHONSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


def file_list(path, names, labels, classes):
    """REAP's (FWT's) file-list format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(label_names=list(classes), image_names=[str(n) for n in names],
                   image_labels=[int(y) for y in labels]), open(path, "w"))


def data():
    """miniImageNet's base.json, then the four targets' pools as protocol A reads them. base.json has the split's 64
    training classes with 600 images each, picked as mini-imagenet-tools picks them. A class's ILSVRC training images
    are sorted by their number, and the split's file name ends in the 1-based index into that order. In a smoke test,
    CUB's first 64 classes x 30 images stand in."""
    t0 = time.time()
    if QUICK:
        tab, classes = A16.table("cub")
        tab = tab[tab.y < 64].groupby("y").head(30)
        file_list(OUT / "miniImagenet" / "base.json", tab.path, tab.y, classes[:64])
    else:
        split = pd.read_csv(IMAGENET / "miniimagenet_train.csv")
        classes = sorted(split.label.unique())
        names, labels = [], []
        for i, c in enumerate(classes):
            files = sorted((IMAGENET / "ILSVRC" / "Data" / "CLS-LOC" / "train" / c).glob("*.JPEG"),
                           key=lambda p: int(p.stem.rsplit("_", 1)[1]))
            pick = [int(f[f.index(".") - 4:f.index(".")]) - 1 for f in split.filename[split.label == c]]
            names += [files[j] for j in pick]
            labels += [i] * len(pick)
        assert len(classes) == 64 and len(names) == 64 * 600 == len(set(names)), (len(classes), len(names))
        file_list(OUT / "miniImagenet" / "base.json", names, labels, classes)
    for name in A16.DATA_A:
        tab, classes = A16.table(name)
        if QUICK:
            tab = tab.groupby("y").head(20)
        file_list(OUT / "targets" / f"{name}.json", tab.path, tab.y, classes)
    A16.manifest("reap_data", n_base=len(json.load(open(OUT / "miniImagenet" / "base.json"))["image_names"]),
                 seconds=round(time.time() - t0))


def start_vit(R, c):
    """Network c in REAP's ViT. Every DINO weight comes from our pipeline's network, and only REAP's learnable_std (the
    scale of its noise registers) keeps REAP's initial value. Plain must equal DINO's released checkpoint, which REAP
    loads."""
    sd = {k: v for k, v in S1.build(A16.B, c).state_dict().items() if not k.startswith("head.")}
    if c == "imagenet":
        ref = torch.load(P.DATA / "dino" / "dino_deitsmall16_pretrain.pth", map_location="cpu")
        assert set(ref) == set(sd) and all(torch.equal(ref[k], sd[k]) for k in ref)
    vit = R.vits.vit_small()
    missing, unexpected = vit.load_state_dict(sd, strict=False)
    assert not unexpected and missing == ["learnable_std"], (missing, unexpected)
    return vit


def train(task):
    """REAP's source stage from network A16.NETS[task]: its BaselineTrain and train(), with its README's options, seed
    0 and its data loader on miniImageNet's base.json. Its test_loop, which tests every target each epoch to keep the
    best checkpoint on each, is replaced by a stub. train() still saves last_model.tar every epoch, and a rerun resumes
    from it. REAP's own --resume does the same, and in both the optimizer starts afresh."""
    c = A16.NETS[task]
    t0 = time.time()
    R = reap()
    params = reap_params(R, c)
    reap_seed(0)
    model = R.BaselineTrain(lambda: start_vit(R, c), params.num_classes, params, tf_path=params.tf_dir).cuda()
    model.test_loop = lambda val_loader, params, epoch: ({"ave": 0.0}, {"ave": "not tested"})
    loader = R.SimpleDataManager(224, batch_size=128).get_data_loader(str(OUT / "miniImagenet" / "base.json"),
                                                                      aug=params.train_aug)
    last, start = Path(params.checkpoint_dir) / "last_model.tar", 0
    if last.exists():
        tmp = torch.load(last, map_location="cpu")
        model.load_state_dict(tmp["state"])
        start = tmp["epoch"] + 1
    torch.cuda.reset_peak_memory_stats()
    R.network_train.train(loader, None, model, start, params.stop_epoch, params)
    A16.manifest("reap_train", task, network=c, start_epoch=start, stop_epoch=params.stop_epoch,
                 iterations_per_epoch=len(loader), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                 reap_args=README_ARGS, seconds=round(time.time() - t0))


def test(task):
    """REAP's frozen test of the last epoch's network. It takes the CLS features of every target image after REAP's
    test transform (square resize to 257, centre crop 224). REAP's ProtoNet.set_forward then runs on them as its
    network_test.py runs it, on N_TEST episodes per target and shot. An episode takes 5 classes, then shot + 15 images
    of each, drawn with RandomState(9000 + 100 x target + shot), so every start sees the same episodes. Writes the
    accuracy per episode to reap/<c>/test.npz."""
    c = A16.NETS[task]
    t0 = time.time()
    R = reap()
    params = reap_params(R, c)
    reap_seed(0)
    state = torch.load(Path(params.checkpoint_dir) / "last_model.tar", map_location="cpu")["state"]
    vit = R.vits.vit_small()
    vit.load_state_dict({k[len("feature."):]: v for k, v in state.items() if k.startswith("feature.")})
    vit = vit.cuda().eval()
    tf = R.TransformLoader(224).get_composed_transform(aug=False)
    yq = np.repeat(np.arange(A16.WAYS), A16.QUERIES)
    res = {}
    for name in A16.DATA_A:
        ds = R.SimpleDataset(str(OUT / "targets" / f"{name}.json"), tf)
        dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=S1.cpus(), pin_memory=True)
        feats, ys = [], []
        with torch.no_grad():
            for x, y in dl:
                feats.append(vit.forward(x.cuda(), params=params).float().cpu())
                ys.append(y)
        F, Y = torch.cat(feats).numpy(), torch.cat(ys).numpy()
        by_class = [np.flatnonzero(Y == k) for k in np.unique(Y)]
        for shot in A16.SHOTS:
            proto = R.ProtoNet(R.vits.vit_small, n_way=A16.WAYS, n_support=shot).cuda().eval()
            proto.n_query = A16.QUERIES
            rng = np.random.RandomState(9000 + 100 * A16.DATA_A.index(name) + shot)
            acc = np.empty(N_TEST)
            for e in range(N_TEST):
                cls = rng.choice(len(by_class), A16.WAYS, replace=False)
                z = np.stack([F[by_class[k][rng.permutation(len(by_class[k]))[:shot + A16.QUERIES]]] for k in cls])
                with torch.no_grad():
                    acc[e] = (proto.set_forward(torch.from_numpy(z), is_feature=True).argmax(1).cpu().numpy()
                              == yq).mean()
            res[f"acc|{name}|{shot}"] = acc
            print(f"{c} {name} {shot}-shot: {100 * acc.mean():.2f} over {N_TEST} episodes", flush=True)
    A16.E10.save(OUT / c / "test.npz", res)
    A16.manifest("reap_test", task, network=c, n_test=N_TEST, seconds=round(time.time() - t0))


def summary():
    """reap/reap.csv. For each target and shot, it gives plain's and ours' accuracy and ours - plain paired on
    episodes, with protocol A's intervals, against REAP's published no-fine-tuning row in docs/leaderboard.md."""
    ours = ["imagenet", "imagenet"] if QUICK else [f"{A16.FAM}_s{s}" for s in A16.SEEDS]   # QUICK: plain as both
    zp, zo = np.load(OUT / "imagenet" / "test.npz"), [np.load(OUT / c / "test.npz") for c in ours]
    L = A16.leaderboard_rows()
    pub = L[(L.method == "REAP") & (L.ft == "×")]
    rows = []
    for name in A16.DATA_A:
        for shot in A16.SHOTS:
            k = f"acc|{name}|{shot}"
            a_p, a_o = 100 * zp[k][None], 100 * np.stack([z[k] for z in zo])
            mp, plo, phi, _ = A16.interval_a(a_p)
            mo, olo, ohi, oi = A16.interval_a(a_o)
            g, glo, ghi, gi = A16.interval_a(a_o - a_p)
            ref = float(pub[pub.shot == shot][name].iloc[0])
            rows.append(dict(target=name, shot=shot, episodes=a_p.shape[1], seeds=len(ours), plain=mp, plain_lo=plo,
                             plain_hi=phi, ours=mo, ours_lo=olo, ours_hi=ohi, ours_interval=oi, gain=g, gain_lo=glo,
                             gain_hi=ghi, gain_interval=gi, reap_published=ref, plain_minus_published=mp - ref,
                             ours_minus_published=mo - ref))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "reap.csv", index=False)
    print(R.to_string(index=False, float_format=lambda v: f"{v:.2f}"), flush=True)
    A16.manifest("reap_summary", rows=rows)


STEPS_TASKED = {"train", "test"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=sorted(STEPS_TASKED | {"data", "summary"}))
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    fn = globals()[a.step]
    if a.step in STEPS_TASKED:
        fn(a.task)
    else:
        fn()


if __name__ == "__main__":
    main()
