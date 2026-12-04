"""Splits and shots.

Split sp is a grouped train/test split of the target (GroupShuffleSplit, seed 10 + sp) with a grouped validation set
taken from the training pool (seed 100 + sp). The shots are k images per class from what is left, for each draw
(RandomState(1000 + sp)). Everything depends only on the labels and groups, so every network sees the same shots."""
import numpy as np

SPLITS = [0, 1, 2, 3, 4]
KS = [5, 20, 50]
OTHER_KS = [5, 20]           # PAD-UFES-20, HIBA and the other later targets: their rarest classes allow k = 5 and 20
REPEATS = 20
TEST_FRAC = 0.2


def make_splits(y, g, nc, splits=SPLITS, ks=KS, repeats=REPEATS, test_frac=TEST_FRAC):
    """{split: dict(te, val, itr, shots={k: [repeats arrays of k indices per class]})}."""
    from sklearn.model_selection import GroupShuffleSplit
    out = {}
    for sp in splits:
        pool, te = next(GroupShuffleSplit(1, test_size=test_frac, random_state=10 + sp).split(y, y, g))
        a, b2 = next(GroupShuffleSplit(1, test_size=0.2, random_state=100 + sp).split(pool, y[pool], g[pool]))
        itr, val = pool[a], pool[b2]
        assert not (set(g[te]) & set(g[pool])) and not (set(g[itr]) & set(g[val]))
        rng = np.random.RandomState(1000 + sp)
        shots = {k: [np.concatenate([rng.choice(itr[y[itr] == c], k, replace=False) for c in range(nc)])
                     for _ in range(repeats)] for k in ks}
        out[sp] = dict(te=te, val=val, itr=itr, shots=shots)
    return out
