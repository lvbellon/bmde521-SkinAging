"""Amendment 11 (pre-registered 2026-12-09 in the outline doc): which skin cell type of the Gur healthy controls carries
the most age signal?

Data: GEO GSE195452 (full Gur study), per-sample MARS-seq UMI tables (genes x 384 wells), healthy-control skin samples
only; cell types from GEO's cell metadata (annotation); age and sex from our atlas (CtrlNNN ids match the atlas persons).

| Item | Choice |
|---|---|
| groups | fibroblasts (Fibro_*, not Fibro_Bad), pericytes (Peri_*), vascular endothelial (Vascular_*), T/NK (T_*, sT*, Treg, sTreg, NK*), myeloid (Mo*, Mf, M_*, DC*), keratinocytes (KRT*) |
| eligibility | person in a group with >= 20 cells; group tested only with >= 4 old and >= 8 young women |
| representation | per group, Gur alone: normalise to 1e4, log1p, 2,000 HVGs (seurat_v3 on counts) within the group, PCA 50 |
| age score | young vs old women, leave-pair-out linear probe (metrics._pair_auc), training on the other young / old people (men included); 200 within-sex permutations (30 pairs each); 4,000 person bootstraps |
| sex score | men vs women under 60, same probe; 200 permutations |
| comparison | each group vs fibroblasts on the women both share: paired bootstrap CI of the AUC difference |

Output: results/tables/gur_celltype_age.csv, gur_celltype_age_diff.csv, gur_celltype_cells.csv.
Usage: python scripts/gur_celltype_age.py
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
import scipy.sparse as sp  # noqa: E402

from src import config, metrics  # noqa: E402

G = Path.home() / "bmde521_data" / "external" / "gur_geo"
T = config.TABLE_DIR
GROUPS = {"Fibroblasts": r"^Fibro_(?!Bad)", "Pericytes": r"^Peri_", "Vascular endothelial": r"^Vascular_",
          "T and NK cells": r"^(T_|sT|Treg|sTreg|NK)", "Myeloid": r"^(Mo|Mf$|M_|DC)", "Keratinocytes": r"^KRT"}
MIN_CELLS, MIN_OLD, MIN_YOUNG = 20, 4, 8


def group_of(a):
    for g, rx in GROUPS.items():
        if re.match(rx, a):
            return g
    return None


def load():
    S = pd.read_csv(G / "samples.csv")
    S = S[S["patient id"].str.startswith("Ctrl") & S.tissue.str.lower().eq("skin")].set_index("sample")
    P = pd.read_csv(G / "people.csv", index_col=0)
    meta = pd.read_csv(G / "meta.txt.gz", sep="\t", low_memory=False)
    meta = meta[(meta.Number_of_cells == 1) & meta.Amp_batch_ID.isin(S.index)].copy()
    meta["group"] = meta.annotation.astype(str).map(group_of)
    meta = meta[meta.group.notna()].set_index("Well_ID")
    mats, obs, genes = [], [], None
    for f in sorted((G / "raw").glob("*.txt.gz")):
        samp = f.name.split("_", 1)[1][:-7]
        X = pd.read_csv(f, sep="\t", index_col=0)
        wells = [w for w in X.columns if w in meta.index]
        if not wells:
            continue
        X = X[wells]
        if genes is None:
            genes = X.index
        X = X.reindex(genes).fillna(0)
        mats.append(sp.csr_matrix(X.values.T.astype(np.float32)))
        o = meta.loc[wells, ["group", "annotation"]].copy()
        o["sample"] = samp
        o["person"] = S.loc[samp, "patient id"]
        o["marker"] = S.loc[samp, "selection marker"]
        obs.append(o)
    a = ad.AnnData(sp.vstack(mats).tocsr(), obs=pd.concat(obs), var=pd.DataFrame(index=genes.astype(str)))
    a.obs = a.obs.join(P, on="person")
    a = a[a.obs.sex.notna()].copy()
    a.var_names_make_unique()
    return a


def embed(a):
    a = a.copy()
    sc.pp.filter_genes(a, min_cells=3)
    try:
        sc.pp.highly_variable_genes(a, n_top_genes=2000, flavor="seurat_v3")
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
    except ValueError:                       # loess fails on very sparse groups: logged fallback (Seurat flavour)
        print("FALLBACK HVG: seurat flavour", flush=True)
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
        sc.pp.highly_variable_genes(a, n_top_genes=2000, flavor="seurat")
    a = a[:, a.var.highly_variable].copy()
    sc.pp.pca(a, n_comps=50, random_state=config.SEED)
    return a.obsm["X_pca"]


def pair_matrix(z, d, pos_people, neg_people, train_people):
    M = np.zeros((len(neg_people), len(pos_people)))
    y = np.isin(d, pos_people).astype(int)
    for i, a in enumerate(neg_people):
        for j, b in enumerate(pos_people):
            tr = np.isin(d, train_people) & ~np.isin(d, [a, b])
            M[i, j] = metrics._pair_auc(z, y, d, tr, a, b, config.SEED)[1]
    return M


def boot(M, rng, n=4000):
    out = np.empty(n)
    for k in range(n):
        out[k] = M[np.ix_(rng.integers(M.shape[0], size=M.shape[0]), rng.integers(M.shape[1], size=M.shape[1]))].mean()
    return out


def null(z, d, pool, n_pos, train_extra, rng, n_perm=200, n_pairs=30):
    out = []
    for _ in range(n_perm):
        pos = rng.choice(pool, n_pos, replace=False)
        neg = np.setdiff1d(pool, pos)
        y = np.isin(d, pos).astype(int)
        tr_people = np.concatenate([pool, train_extra])
        res = []
        for _ in range(n_pairs):
            a, b = rng.choice(neg), rng.choice(pos)
            tr = np.isin(d, tr_people) & ~np.isin(d, [a, b])
            res.append(metrics._pair_auc(z, y, d, tr, a, b, config.SEED)[1])
        out.append(np.mean(res))
    return np.array(out)


def main():
    a = load()
    metrics.set_probe("linear")
    rng = np.random.default_rng(config.SEED)
    cnt = a.obs.groupby(["group", "person"], observed=True).size().rename("cells").reset_index()
    cnt = cnt.join(a.obs.drop_duplicates("person").set_index("person")[["sex", "grp"]], on="person")
    cnt.to_csv(T / "gur_celltype_cells.csv", index=False)
    rows, mats = [], {}
    for g in GROUPS:
        ok = cnt[(cnt.group == g) & (cnt.cells >= MIN_CELLS)].set_index("person")
        yw = ok.index[(ok.sex == "female") & (ok.grp == "young")].values
        ow = ok.index[(ok.sex == "female") & (ok.grp == "old")].values
        ym = ok.index[(ok.sex == "male") & (ok.grp == "young")].values
        row = dict(group=g, n_young_women=len(yw), n_old_women=len(ow), n_people=len(ok),
                   cells=int(ok.cells.sum()))
        if len(ow) < MIN_OLD or len(yw) < MIN_YOUNG:
            row["status"] = "not testable"
            rows.append(row)
            print(row, flush=True)
            continue
        sub = a[(a.obs.group == g).values & a.obs.person.isin(ok.index).values]
        z = embed(sub)
        d = sub.obs.person.values.astype(str)
        M = pair_matrix(z, d, ow, yw, np.concatenate([yw, ow, ym]))
        mats[g] = pd.DataFrame(M, index=yw, columns=ow)
        bs = boot(M, rng)
        nl = null(z, d, np.concatenate([yw, ow]), len(ow), ym, rng)
        row.update(status="tested", age_auc=M.mean(), age_lo=np.percentile(bs, 2.5), age_hi=np.percentile(bs, 97.5),
                   age_null=nl.mean(), age_p=((nl >= M.mean() - 1e-12).sum() + 1) / (len(nl) + 1))
        u60 = ok.index[ok.grp.isin(["young", "middle"])].values
        men = np.intersect1d(u60, ok.index[ok.sex == "male"])
        wom = np.intersect1d(u60, ok.index[ok.sex == "female"])
        if len(men) >= 4 and len(wom) >= 8:
            keep = np.isin(d, u60)
            Ms = pair_matrix(z[keep], d[keep], men, wom, u60)
            bs2 = boot(Ms, rng)
            nl2 = null(z[keep], d[keep], u60, len(men), np.array([], dtype=str), rng)
            row.update(sex_auc=Ms.mean(), sex_lo=np.percentile(bs2, 2.5), sex_hi=np.percentile(bs2, 97.5),
                       sex_p=((nl2 >= Ms.mean() - 1e-12).sum() + 1) / (len(nl2) + 1), n_men=len(men), n_women_u60=len(wom))
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    pd.DataFrame(rows).to_csv(T / "gur_celltype_age.csv", index=False)

    diffs = []
    if "Fibroblasts" in mats:
        F = mats["Fibroblasts"]
        for g, M in mats.items():
            if g == "Fibroblasts":
                continue
            yy, oo = np.intersect1d(F.index, M.index), np.intersect1d(F.columns, M.columns)
            if len(oo) < 2 or len(yy) < 2:
                continue
            A, B = M.loc[yy, oo].values, F.loc[yy, oo].values
            out = []
            for _ in range(4000):
                r, c = rng.integers(len(yy), size=len(yy)), rng.integers(len(oo), size=len(oo))
                out.append(A[np.ix_(r, c)].mean() - B[np.ix_(r, c)].mean())
            diffs.append(dict(group=g, shared_young=len(yy), shared_old=len(oo), auc_group=A.mean(), auc_fibro=B.mean(),
                              diff=A.mean() - B.mean(), lo=np.percentile(out, 2.5), hi=np.percentile(out, 97.5)))
    pd.DataFrame(diffs).to_csv(T / "gur_celltype_age_diff.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(diffs).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
