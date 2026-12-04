"""Where does the network look? Does PlantVillage training (leaves with disease spots on a plain background) move
attention onto the lesion, and does that track the few-shot gain?

This attention test (stage 7) compares lesion masks with the CLS-token attention of the last block (mean over heads)
of every ViT network. The masks are the ISIC 2018 Task 1 training ground truth, for the same 2,594 dermoscopy images
as the attribute probes of the credibility checks (e2_credibility.py). The networks are DINO ViT-S (ImageNet only,
every source run and seed, the PlantVillage ablations), supervised ViT-S (DeiT-S, where PlantVillage does not help)
and DINO ViT-B (from e2_second_dino.py).

The statistic per image is the share of the CLS token's attention to patches that falls on lesion pixels. Uniform
attention would give the lesion's share of the image. Attention that is merely centred gives the share on another
image's lesion mask (the "shuffled" baseline, since lesions are usually near the centre). The lesion-specific part is
the difference of the two.

Steps (SLURM jobs in longleaf/3_what_carries_the_gain/where_it_looks/, where the masks job also downloads the masks):
  masks       lesion masks -> 14 x 14 patch fractions, same resize and crop as the image cache (CPU)
  attention   CLS attention of every condition on the 2,594 images (GPU)
  summarize   -> pilot/out_s7/summary.txt (CPU)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_pilot as P    # noqa: E402
import e1_screen as S1  # noqa: E402
import e2_credibility as S4  # noqa: E402

OUT = P.ROOT / "pilot" / "out_s7"
MASKS = S4.ISIC / "ISIC2018_Task1_Training_GroundTruth"
VITS = ["vits_dino", "vits_sup", "vitb_dino"]
N_BOOT = 2000


def masks():
    from PIL import Image
    from torchvision import transforms
    tab, _ = S4.load_isic("isic_attr")
    tf = transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224), transforms.PILToTensor()])
    out = np.empty((len(tab), 196), np.float32)
    for i, g in enumerate(tab["group"]):
        m = tf(Image.open(MASKS / f"{g}_segmentation.png").convert("L")).float().div(255)[0]
        out[i] = m.reshape(14, 16, 14, 16).mean((1, 3)).reshape(-1).numpy()
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "lesion_patches.npy", out)
    print(f"masks: {len(out)} images; lesion share of the image: mean {out.mean():.3f}, "
          f"median {np.median(out.mean(1)):.3f}", flush=True)


@torch.no_grad()
def attention():
    dev = P.device()
    _, images = S4.load_isic("isic_attr")
    for b in VITS:
        conds = S4.base_conditions(b)
        mean, std = S1.norm_stats(b)
        mean = torch.tensor(mean).view(1, 3, 1, 1).to(dev); std = torch.tensor(std).view(1, 3, 1, 1).to(dev)
        (OUT / b).mkdir(parents=True, exist_ok=True)
        for cond in conds:
            path = OUT / b / f"attn_{cond}.npy"
            if path.exists():
                continue
            t0 = time.time()
            m = S1.build(b, cond).eval().to(dev)
            attn = m.blocks[-1].attn
            attn.fused_attn = False                       # explicit softmax path, so the weights can be read
            got = []
            h = attn.attn_drop.register_forward_hook(lambda mod, inp, out: got.append(inp[0][:, :, 0, m.num_prefix_tokens:]))
            res = []
            for s in range(0, len(images), 128):
                x = torch.from_numpy(np.array(images[s:s + 128])).to(dev).float().div_(255)
                got.clear()
                m.forward_features((x - mean) / std)
                res.append(got[0].float().cpu().numpy().astype(np.float16))   # (batch, heads, 196)
            h.remove()
            np.save(path, np.concatenate(res))
            print(f"{b} {cond}: {time.time() - t0:.0f}s", flush=True)
            del m
            if dev.type == "cuda":
                torch.cuda.empty_cache()


def on_lesion(A, M, perm):
    """Per image: share of CLS-to-patch attention (mean over heads) on its lesion pixels, the same on another image's
    lesion (perm), and the normalised entropy of the attention."""
    a = A.astype(np.float64).mean(1)
    a /= a.sum(1, keepdims=True)
    ent = -(a * np.log(a + 1e-12)).sum(1) / np.log(a.shape[1])
    return (a * M).sum(1), (a * M[perm]).sum(1), ent


def few_shot_ba(b, cond):
    """The screen's HAM10000 few-shot balanced accuracy for a condition (best readout, mean over splits and k)."""
    p = S1.OUT / b / "ham" / f"preds_{cond}.npz"
    if not p.exists():
        return np.nan
    S = np.load(p)
    y = S1.load_target("ham")[0]["y"].values
    out = []
    for sp in S1.SPLITS:
        yte = y[S[f"split|{sp}|te"]]
        for k in S1.KS:
            r = max(S1.readouts(b), key=lambda r: S[f"{r}|{sp}|{k}|val_ba"].mean())
            out.append(np.mean([[(pr[yte == c] == c).mean() for c in range(7)] for pr in S[f"{r}|{sp}|{k}|test_pred"]]))
    return 100 * float(np.mean(out))


def summarize():
    M = np.load(OUT / "lesion_patches.npy").astype(np.float64)
    area = M.mean(1)
    rng = np.random.RandomState(0)
    q = np.random.RandomState(1).permutation(len(M))
    perm = np.empty_like(q)
    perm[q] = np.roll(q, -1)                     # each image paired with the next one in a random cycle (never itself)
    L = ["Leaves to Lesions -- stage 7: CLS attention on the lesion (ISIC 2018 Task 1 masks, 2,594 images).",
         f"Lesion share of the image (uniform attention): mean {100 * area.mean():.1f}%.", ""]
    rows, diffs = [], []
    for b in VITS:
        files = {p.stem[5:]: p for p in sorted((OUT / b).glob("attn_*.npy"))} if (OUT / b).exists() else {}
        if "imagenet" not in files:
            continue
        per = {c: on_lesion(np.load(p), M, perm) for c, p in files.items()}
        for c, (on, sh, ent) in per.items():
            rows.append(dict(backbone=b, cond=c, family=S1.family(c), on_lesion=100 * on.mean(),
                             on_shuffled=100 * sh.mean(), specific=100 * (on - sh).mean(), entropy=ent.mean(),
                             ham_ba=few_shot_ba(b, c)))
        fams = sorted({S1.family(c) for c in per} - {"imagenet"})
        for what, val in [("on_lesion", lambda r: r[0]), ("specific", lambda r: r[0] - r[1])]:
            base = val(per["imagenet"])
            for f in fams:
                D = np.stack([val(per[c]) - base for c in per if S1.family(c) == f])     # seeds x images
                ns, ni = D.shape
                bs = np.array([D[rng.randint(0, ns, ns)][:, rng.randint(0, ni, ni)].mean() for _ in range(N_BOOT)])
                lo, hi = np.percentile(bs, [2.5, 97.5])
                diffs.append(dict(backbone=b, measure=what, family=f, seeds=ns, diff_points=100 * D.mean(),
                                  lo=100 * lo, hi=100 * hi, images_up=f"{100 * (D.mean(0) > 0).mean():.0f}%"))
    OUT.mkdir(parents=True, exist_ok=True)
    tab, dif = pd.DataFrame(rows), pd.DataFrame(diffs)
    tab.to_csv(OUT / "attention.csv", index=False); dif.to_csv(OUT / "attention_diff.csv", index=False)
    if not tab.empty:
        L.append("Share of CLS attention on the image's lesion pixels (%), on another image's lesion (centre bias), "
                 "their difference (lesion-specific), normalised entropy, and the stage-1 HAM10000 few-shot balanced "
                 "accuracy, mean over seeds:\n")
        L.append(tab.groupby(["backbone", "family"])[["on_lesion", "on_shuffled", "specific", "entropy", "ham_ba"]]
                 .mean().round(3).to_string())
        L.append("\nSource minus ImageNet (points; 95% CI over seeds x images; share of images where the seed mean "
                 "moved towards the lesion):\n")
        L.append(dif.round(2).to_string(index=False))
        L.append("\nAcross the conditions of each backbone: Spearman correlation between attention on the lesion and "
                 "HAM10000 few-shot accuracy:\n")
        for b, g in tab.dropna(subset=["ham_ba"]).groupby("backbone"):
            L.append(f"  {b}: rho = {g.on_lesion.corr(g.ham_ba, method='spearman'):+.2f} (lesion-specific: "
                     f"{g.specific.corr(g.ham_ba, method='spearman'):+.2f}) over {len(g)} conditions")
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["masks", "attention", "summarize"])
    a = ap.parse_args()
    {"masks": masks, "attention": attention, "summarize": summarize}[a.step]()
