"""Evaluate every method on the EXTERNAL real-age test dataset (Gur 2022 fibroblasts, 53 healthy people, one study).

Person level (fixed 2026-12-05, src/gur.py): Gur has 91 samples from 53 people; "donor" below = person (young 23,
old 7), so a held-out person has no other sample in training and permutations keep each person's samples together.

| Metric | How |
|---|---|
| young/old AUC | held-out young + old donor pairs (as in the benchmark; 150 random pairs of 23 x 7 = 161), balanced weights; shuffled control: donor ages permuted (10 times, same pairs) |
| continuous age | all 53 people; leave-one-person-out ridge, Spearman(predicted, true age); 200 permutations -> p (metrics.age_regression_permutation) |
| Gur mixing | share of the 30 nearest neighbours of Gur cells that come from other datasets (0 = Gur stays apart) |
| Gur cell type | share of Gur cells whose 30 nearest NON-Gur neighbours are mostly fibroblasts (cell type kept) |
Reference: Gur alone, PCA (50 and 10 PCs) of log-normalized counts, no integration.
Output: results/tables/gur_external.csv
Usage: python scripts/evaluate_gur.py [--n-pairs 150] [--n-perm 200] [--methods ...] [--out file.csv] [--no-reference]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

from src import config, gur, metrics  # noqa: E402

DATA = config.PROCESSED_DIR / "combined_hvg_gur.h5ad"
EMB = config.PROCESSED_DIR / "embeddings_gur"
GUR = "Gur_2022_external"
METHODS = ["unintegrated_pca_d10", "harmony_d10", "scvi", "sccobra", "cellanova_d10"]


def pair_auc(z, y, donors, pairs, seed=config.SEED):
    res = [metrics._pair_auc(z, y, donors, np.ones(len(y), bool) & ~np.isin(donors, [a, b]), a, b, seed) for a, b in pairs]
    return np.mean(res, axis=0)


def gur_neighbours(z, obs, k=30):
    is_gur = (obs.dataset.astype(str) == GUR).values
    nn = NearestNeighbors(n_neighbors=k + 1).fit(z)
    _, idx = nn.kneighbors(z[is_gur])
    mixing = (~is_gur[idx[:, 1:]]).mean()
    nn2 = NearestNeighbors(n_neighbors=k).fit(z[~is_gur])
    _, idx2 = nn2.kneighbors(z[is_gur])
    ct = np.asarray(obs.cell_type.astype(str), dtype=str)[~is_gur]
    celltype = ((ct[idx2] == "Fibroblasts").mean(axis=1) > 0.5).mean()
    return mixing, celltype


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pairs", type=int, default=150)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--methods", nargs="*", default=METHODS)
    ap.add_argument("--out", default="gur_external.csv")
    ap.add_argument("--no-reference", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(config.SEED)
    adata = ad.read_h5ad(DATA)
    adata.obs = gur.to_person_level(adata.obs)   # Gur: 91 samples -> 53 people (src/gur.py)
    obs = adata.obs
    groups = metrics.eligible_groups(obs, [GUR])
    g = obs.dataset.astype(str).values == GUR
    donors = obs.donor_key.values[g].astype(str)
    y = (obs.age_group.values[g].astype(str) == "old").astype(int)
    lab = obs[g].drop_duplicates("donor_key").set_index("donor_key").age_group.astype(str)
    young, old = lab.index[lab == "young"].values, lab.index[lab == "old"].values
    all_pairs = [(a, b) for a in young for b in old]
    pairs = [all_pairs[i] for i in rng.choice(len(all_pairs), min(args.n_pairs, len(all_pairs)), replace=False)]
    keep_age = np.isin(donors, np.concatenate([young, old]))
    shuffles = []   # (labels, pairs drawn from the shuffled labels)
    lab_yo = lab[lab.isin(["young", "old"])]
    for _ in range(10):
        s = dict(zip(lab_yo.index, rng.permutation(lab_yo.values)))
        sy = [d for d, v in s.items() if v == "young"]
        so = [d for d, v in s.items() if v == "old"]
        sp = [(sy[i], so[j]) for i, j in zip(rng.integers(len(sy), size=len(pairs)), rng.integers(len(so), size=len(pairs)))]
        shuffles.append((s, list(dict.fromkeys(sp))))

    embs = {}
    for m in args.methods:
        f = EMB / f"{m}.npy"
        if f.exists():
            embs[m] = pd.DataFrame(np.load(f), index=np.load(EMB / f"{m}.obs_names.npy")).reindex(obs.index).values
    ref = {} if args.no_reference else {f"reference_d{d}": metrics.reference_embeddings(adata, [GUR], n_pcs=d)[GUR]
                                         for d in (50, 10)}

    rows = []
    for name in list(embs) + list(ref):
        if name in embs:
            z_all = embs[name]
            zg = z_all[g]
            mixing, celltype = gur_neighbours(z_all, obs)
            o_reg, z_reg = obs, z_all
        else:
            zr, names = ref[name]
            zg = pd.DataFrame(zr, index=names).reindex(obs.index[g]).values
            mixing = celltype = np.nan
            o_reg, z_reg = obs.loc[names], zr
        zz, yy, dd = zg[keep_age], y[keep_age], donors[keep_age]
        cell_auc, donor_auc = pair_auc(zz, yy, dd, pairs)
        sh = []
        for s, sp in shuffles:
            ys = np.array([1 if s[d] == "old" else 0 for d in dd])
            sh.append(pair_auc(zz, ys, dd, sp)[0])
        reg = metrics.age_regression_permutation(o_reg, z_reg, groups, GUR, n_perm=args.n_perm)
        ob = reg[reg.observed].iloc[0]
        nl = reg[~reg.observed].spearman.values
        rows.append(dict(method=name, cell_auc=cell_auc, donor_auc=donor_auc, cell_auc_shuffled=np.mean(sh),
                         spearman=ob.spearman, spearman_null_mean=nl.mean(),
                         spearman_p=((nl >= ob.spearman - 1e-12).sum() + 1) / (len(nl) + 1),
                         gur_mixing=mixing, gur_celltype_kept=celltype))
        print(pd.DataFrame(rows[-1:]).round(3).to_string(index=False, header=len(rows) == 1), flush=True)
    tab = pd.DataFrame(rows)
    if "reference_d50" in set(tab.method):
        ref_auc, ref_sh = tab.set_index("method").loc["reference_d50", ["cell_auc", "cell_auc_shuffled"]]
        tab["calibrated_score"] = (tab.cell_auc - tab.cell_auc_shuffled) / (ref_auc - ref_sh)
    tab.to_csv(config.TABLE_DIR / args.out, index=False)
    pd.set_option("display.width", 220)
    print("\n", tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
