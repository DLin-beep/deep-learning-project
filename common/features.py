"""The extraction loop: a network's readouts on one target's cached images, one feature file per condition."""
import os
import time

import numpy as np
import torch

from common.backbones import norm_stats, stage_features
from common.data import device


@torch.no_grad()
def extract(b, label, conds, tab, images, d, build, batch=256):
    """Save the readouts of build(b, cond) on the cached images (tab, images) for each condition in conds, as one
    float16 array per readout plus the labels in d/feats_<cond>.npz (through a .tmp file). Finished conditions are
    skipped, and label starts each progress line."""
    dev = device()
    d.mkdir(parents=True, exist_ok=True)
    mean, std = norm_stats(b)
    mean = torch.tensor(mean).view(1, 3, 1, 1).to(dev); std = torch.tensor(std).view(1, 3, 1, 1).to(dev)
    for cond in conds:
        path = d / f"feats_{cond}.npz"
        if path.exists():
            continue
        t0 = time.time()
        m = build(b, cond).eval().to(dev)
        feats = {}
        for s in range(0, len(tab), batch):
            x = torch.from_numpy(np.array(images[s:s + batch])).to(dev).float().div_(255)
            for k, v in stage_features(b, m, (x - mean) / std).items():
                feats.setdefault(k, []).append(v.cpu().numpy().astype(np.float16))
        tmp = d / f"feats_{cond}.tmp.npz"
        np.savez(tmp, **{k: np.concatenate(v) for k, v in feats.items()}, y=tab["y"].values)
        os.replace(tmp, path)
        print(f"{label} {cond}: {time.time() - t0:.0f}s", flush=True)
        del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()
