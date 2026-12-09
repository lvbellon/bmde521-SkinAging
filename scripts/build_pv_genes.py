"""Gur evaluation data on 3,000 HVG + 2,000 PERSON-VARIABLE genes (2026-12-07; variant "pv").

Why: our HVG (variable between cell types) hold 11 % of Gur-expressed genes. On Gur alone, the 3,000 genes that vary
most between people (no ages used) raise donor AUC 0.81 -> 0.88, also in women only and without sex genes
(gur_gene_coverage.csv). Age is a person-level variable, so it can only live in genes that differ between people.

| Step | How | Leakage guard |
|---|---|---|
| 1 Person-variable score | Skin Explorer only (never Gur). Same kept cells as combine.build (same seed), <= 200 per donor. In each dataset x cell type with >= 3 donors of >= 20 cells: log-normalise, ratio = variance of donor means / (mean within-donor variance / mean cells per donor); genes detected in < 1 % of the group's cells score 0; percentile rank of the ratio. Gene score = mean percentile, each dataset weighted equally | no age labels; no Gur cells |
| 2 Gene list | the 3,000 HVG (same order) + the 2,000 best-scoring genes that are not HVG, not MT- / RPL / RPS, not sex-linked, and present in the Gur atlas | - |
| 3 Matrix | same 86,522 cells as combined_hvg_gur.h5ad (same obs), raw counts on the new genes; Gur aligned as in run_gur_external.build | - |

Outputs: <data>/processed/combined_pv_gur.h5ad (+ .json), results/tables/pv_genes.csv (score of every scored gene).
Then run anything with SKIN_GUR_VARIANT=pv (embeddings go to <data>/processed/embeddings_gur_pv/).
Usage: python scripts/build_pv_genes.py
"""
import json
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import combine, config, io_utils, splits  # noqa: E402

N_PV = 2000
CELLS_PER_DONOR = 200
MIN_CELLS, MIN_DONORS = 20, 3
ATLAS = Path.home() / "bmde521_data" / "external" / "steele" / "human_dermal_fibroblast_atlas.h5ad"
BASE = config.PROCESSED_DIR / "combined_hvg_gur.h5ad"
OUT = config.PROCESSED_DIR / "combined_pv_gur.h5ad"
GUR = "Gur_2022_external"
SEX_GENES = {"XIST", "TSIX", "JPX", "FTX", "RPS4Y1", "DDX3Y", "UTY", "KDM5D", "EIF1AY", "USP9Y", "ZFY", "NLGN4Y",
             "TXLNGY", "PRKY", "TTTY15", "TTTY14", "LINC00278", "KDM5C", "KDM6A", "DDX3X", "EIF1AX", "ZFX", "RPS4X",
             "SMC1A", "PRKX", "NLGN4X"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def lognorm(X):
    X = sp.csr_matrix(X, dtype=np.float32)
    s = np.asarray(X.sum(1)).ravel()
    X = sp.diags(1e4 / np.maximum(s, 1)) @ X
    X.data = np.log1p(X.data)
    return sp.csr_matrix(X)


def group_scores(X, donors):
    """Percentile rank of between-donor / within-donor variance ratio per gene (one dataset x cell type group)."""
    codes, _ = pd.factorize(donors)
    M = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))))
    n = np.bincount(codes).astype(float)[:, None]
    mean = np.asarray((M @ X).todense()) / n
    sq = np.asarray((M @ X.multiply(X)).todense()) / n
    within = np.clip(sq - mean ** 2, 0, None).mean(0)
    ratio = mean.var(0) / (within / n.mean() + 1e-6)
    detected = np.asarray((X > 0).mean(0)).ravel() >= 0.01
    pct = pd.Series(ratio).rank(pct=True).values
    return np.where(detected, pct, 0.0)


def main():
    files = config.h5ad_files()
    rng = np.random.default_rng(config.SEED)
    donor_splits = splits.load_splits()
    genes = combine.shared_genes(files)
    tables = [combine.cell_table(f, donor_splits, rng) for f in files]   # same rng sequence as combine.build
    base = ad.read_h5ad(BASE)
    hvg = list(base.var_names)
    log(f"{len(files)} files, {len(genes):,} shared genes, base {base.shape}")

    # ---- 1. person-variable scores (Skin Explorer only, no ages)
    srng = np.random.default_rng(config.SEED + 7)
    per_ds = []
    for f, t in zip(files, tables):
        pick = []
        for _, idx in t.groupby("donor_id", observed=True).indices.items():
            pick.append(idx if len(idx) <= CELLS_PER_DONOR else srng.choice(idx, CELLS_PER_DONOR, replace=False))
        sub = t.iloc[np.sort(np.concatenate(pick))]
        gpos = io_utils.read_var(f).index.get_indexer(genes)
        X = lognorm(io_utils.read_csr_rows(f, combine.COUNTS, sub["row"].values, gpos))
        sc_ds = []
        for ct, idx in sub.groupby("cell_type", observed=True).indices.items():
            d = sub["donor_id"].values[idx]
            vc = pd.Series(d).value_counts()
            ok_d = vc.index[vc >= MIN_CELLS]
            if len(ok_d) < MIN_DONORS:
                continue
            keep = idx[np.isin(d, ok_d)]
            sc_ds.append(group_scores(X[keep], sub["donor_id"].values[keep]))
        if sc_ds:
            per_ds.append(np.mean(sc_ds, axis=0))
        log(f"  {t['dataset'].iloc[0]}: {len(sub):,} cells, {len(sc_ds)} cell-type groups")
    score = pd.Series(np.mean(per_ds, axis=0), index=genes, name="pv_score")

    atlas = ad.read_h5ad(ATLAS, backed="r")
    gur_genes = set(atlas.var["feature_name"].astype(str))
    ok = (~score.index.isin(hvg) & ~score.index.str.match(r"^(MT-|RPL|RPS)") & ~score.index.isin(list(SEX_GENES))
          & score.index.isin(list(gur_genes)))
    pv = list(score[ok].sort_values(ascending=False).index[:N_PV])
    tab = pd.DataFrame({"pv_score": score, "in_hvg": score.index.isin(hvg), "selected": score.index.isin(pv)})
    tab.sort_values("pv_score", ascending=False).to_csv(config.TABLE_DIR / "pv_genes.csv")
    new_genes = hvg + pv
    log(f"{len(per_ds)} datasets scored; {len(pv)} person-variable genes added -> {len(new_genes)} genes")

    # ---- 2. Skin Explorer cells of the base file, all new genes
    se = base.obs.dataset.astype(str) != GUR
    want = pd.Index(base.obs_names[se.values])
    mats, names = [], []
    for f, t in zip(files, tables):
        ds = t["dataset"].iloc[0]
        full = pd.Index(t.index.astype(str))
        if not full.isin(want).any():
            full = pd.Index(ds + "___" + t.index.astype(str))
        hit = full.isin(want)
        if not hit.any():
            continue
        rows = t["row"].values[hit]
        order = np.argsort(rows)
        gpos = io_utils.read_var(f).index.get_indexer(new_genes)
        assert (gpos >= 0).all()
        mats.append(io_utils.read_csr_rows(f, combine.COUNTS, rows[order], gpos).astype(np.float32))
        names.append(full[hit][order])
    names = pd.Index(np.concatenate(names))
    assert names.is_unique and set(names) == set(want), f"cell match failed: {len(set(want) - set(names))} missing"
    Xse = sp.vstack(mats, format="csr")
    Xse = Xse[pd.Index(names).get_indexer(want)]
    log(f"Skin Explorer part: {Xse.shape}")

    # ---- 3. Gur cells of the base file, aligned to the new genes (as run_gur_external.build)
    gur_names = pd.Index(base.obs_names[~se.values])
    a = atlas.to_memory()
    raw = a.raw.to_adata()
    raw = raw[raw.obs_names.isin(gur_names.str.removeprefix("gur_"))]
    sym = pd.Series(raw.var_names).map(a.var["feature_name"].astype(str)).fillna(pd.Series(raw.var_names)).values
    col = pd.Series(np.arange(len(sym)), index=sym)
    G = sp.lil_matrix((len(sym), len(new_genes)))
    for j, gname in enumerate(new_genes):
        if gname in col.index:
            for i in np.atleast_1d(col[gname]):
                G[i, j] = 1.0
    Xg = sp.csr_matrix(sp.csr_matrix(raw.X) @ G.tocsr())
    Xg.data = np.rint(Xg.data)
    Xg = Xg[pd.Index("gur_" + raw.obs_names.astype(str)).get_indexer(gur_names)]
    log(f"Gur part: {Xg.shape}")

    X = sp.vstack([Xse, Xg], format="csr")
    obs = pd.concat([base.obs.loc[want], base.obs.loc[gur_names]]).loc[base.obs_names]
    order = pd.Index(list(want) + list(gur_names)).get_indexer(base.obs_names)
    out = ad.AnnData(X[order], obs=obs, var=pd.DataFrame({"set": ["hvg"] * len(hvg) + ["person_variable"] * len(pv)},
                                                         index=new_genes))
    # sanity: the HVG part must equal the base counts
    diff = abs(out[:, hvg].X - base.X).sum()
    log(f"HVG counts identical to base: {diff == 0} (abs diff {diff:.0f})")
    out.uns["pv_genes"] = {"n_hvg": len(hvg), "n_pv": len(pv), "cells_per_donor": CELLS_PER_DONOR,
                           "min_cells": MIN_CELLS, "min_donors": MIN_DONORS, "datasets_scored": len(per_ds)}
    out.write_h5ad(OUT, compression="gzip")
    OUT.with_suffix(".json").write_text(json.dumps(out.uns["pv_genes"], indent=2))
    log(f"wrote {OUT} {out.shape}")


if __name__ == "__main__":
    main()
