"""Each seed's gain over plain in the final grid and in the REAP runs, for the paper's "every seed ahead".

Reads the per-episode accuracies that benchmark.py (final_a/<network>__<target>__<shot>.npz) and reap_test.py
(reap/<network>/test.npz) wrote. Writes outputs/benchmark/seeds.csv with each seed's gain (ours - plain, the mean over the
same episodes, in points) for each run, target, shot and method. Nothing is refit, and it takes seconds on a CPU.
As a check, the mean over seeds must equal the gain in protocol_a.csv and reap/reap.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
for _d in [_ROOT] + sorted(p for p in (_ROOT / "experiments").iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # common/, then every experiment folder
    sys.path.insert(0, str(_d))
import first_pilot as P        # noqa: E402

OUT = P.ROOT / "outputs" / "benchmark"
OURS = [f"pairs_coil_s{s}" for s in range(6)]
TARGETS, SHOTS, METHODS = ["isic", "chestx", "eurosat", "cropdisease"], [1, 5], ["lp", "lora", "ft"]


def main():
    rows = []
    for t in TARGETS:
        for shot in SHOTS:
            zp = np.load(OUT / "final_a" / f"imagenet__{t}__{shot}.npz")
            zo = [np.load(OUT / "final_a" / f"{c}__{t}__{shot}.npz") for c in OURS]
            for m in METHODS:
                rows += [dict(run="protocol_a", target=t, shot=shot, method=m, seed=s,
                              gain=100 * float((z[f"acc|{m}"] - zp[f"acc|{m}"]).mean())) for s, z in enumerate(zo)]
            key = f"acc|{t}|{shot}"
            rp = np.load(OUT / "reap" / "imagenet" / "test.npz")[key]
            rows += [dict(run="reap", target=t, shot=shot, method="reap", seed=s,
                          gain=100 * float((np.load(OUT / "reap" / c / "test.npz")[key] - rp).mean()))
                     for s, c in enumerate(OURS)]
    df = pd.DataFrame(rows)
    # the mean over seeds is each table's gain
    A = pd.read_csv(OUT / "protocol_a.csv").set_index(["target", "shot", "method"]).gain
    R = pd.read_csv(OUT / "reap" / "reap.csv").set_index(["target", "shot"]).gain
    for (run, t, shot, m), g in df.groupby(["run", "target", "shot", "method"]).gain:
        ref = A[t, shot, m] if run == "protocol_a" else R[t, shot]
        assert abs(g.mean() - ref) < 1e-9, (run, t, shot, m, g.mean(), ref)
    df.to_csv(OUT / "seeds.csv", index=False)
    s = df.groupby(["run", "target", "shot", "method"]).gain.agg(
        seeds_ahead=lambda g: f"{int((g > 0).sum())}/{len(g)}", lowest="min", highest="max", mean="mean")
    print(s.round(2).to_string(), flush=True)


if __name__ == "__main__":
    main()
