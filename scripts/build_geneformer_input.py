"""Full-gene counts for the Geneformer embedding (2026-12-08, Amendment 1 of the frozen plan; exploratory).

Geneformer ranks ALL expressed genes of a cell, so our 3,000-gene matrix is not enough. Same 86,522 cells and obs as
combined_hvg_gur.h5ad; raw counts on every gene that is (a) shared by all Skin Explorer files, (b) in the Gur atlas and
(c) in Geneformer's V2 token dictionary (gene symbol -> Ensembl id via gene_name_id_dict_gc104M.pkl).
Cell matching and Gur alignment are copied from scripts/build_pv_genes.py (same checks).
Output: <data>/processed/combined_full_gur.h5ad (var: symbol index, column `ensembl`)
Usage: python scripts/build_geneformer_input.py
"""
import pickle
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import combine, config, io_utils, splits  # noqa: E402

GF = Path.home() / "bmde521_data" / "models" / "Geneformer" / "geneformer"
ATLAS = Path.home() / "bmde521_data" / "external" / "steele" / "human_dermal_fibroblast_atlas.h5ad"
BASE = config.PROCESSED_DIR / "combined_hvg_gur.h5ad"
OUT = config.PROCESSED_DIR / "combined_full_gur.h5ad"
GUR = "Gur_2022_external"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    files = config.h5ad_files()
    rng = np.random.default_rng(config.SEED)
    donor_splits = splits.load_splits()
    shared = combine.shared_genes(files)
    tables = [combine.cell_table(f, donor_splits, rng) for f in files]   # same rng sequence as combine.build
    base = ad.read_h5ad(BASE)
    name_id = pickle.load(open(GF / "gene_name_id_dict_gc104M.pkl", "rb"))
    tokens = pickle.load(open(GF / "token_dictionary_gc104M.pkl", "rb"))
    atlas = ad.read_h5ad(ATLAS, backed="r")
    gur_genes = set(atlas.var["feature_name"].astype(str))
    genes = [g for g in shared if g in gur_genes and name_id.get(g) in tokens]
    log(f"{len(shared):,} shared genes -> {len(genes):,} also in Gur and in the Geneformer vocabulary")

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
        gpos = io_utils.read_var(f).index.get_indexer(genes)
        assert (gpos >= 0).all()
        mats.append(io_utils.read_csr_rows(f, combine.COUNTS, rows[order], gpos).astype(np.float32))
        names.append(full[hit][order])
        log(f"  {ds}: {hit.sum():,} cells")
    names = pd.Index(np.concatenate(names))
    assert names.is_unique and set(names) == set(want), f"cell match failed: {len(set(want) - set(names))} missing"
    Xse = sp.vstack(mats, format="csr")[names.get_indexer(want)]

    gur_names = pd.Index(base.obs_names[~se.values])
    a = atlas.to_memory()
    raw = a.raw.to_adata()
    raw = raw[raw.obs_names.isin(gur_names.str.removeprefix("gur_"))]
    sym = pd.Series(raw.var_names).map(a.var["feature_name"].astype(str)).fillna(pd.Series(raw.var_names)).values
    col = pd.Series(np.arange(len(sym)), index=sym)
    G = sp.lil_matrix((len(sym), len(genes)))
    for j, gname in enumerate(genes):
        if gname in col.index:
            for i in np.atleast_1d(col[gname]):
                G[i, j] = 1.0
    Xg = sp.csr_matrix(sp.csr_matrix(raw.X) @ G.tocsr())
    Xg.data = np.rint(Xg.data)
    Xg = Xg[pd.Index("gur_" + raw.obs_names.astype(str)).get_indexer(gur_names)]

    X = sp.vstack([Xse, Xg], format="csr")
    obs = pd.concat([base.obs.loc[want], base.obs.loc[gur_names]]).loc[base.obs_names]
    order = pd.Index(list(want) + list(gur_names)).get_indexer(base.obs_names)
    out = ad.AnnData(X[order], obs=obs, var=pd.DataFrame({"ensembl": [name_id[g] for g in genes]}, index=genes))
    hv = [g for g in base.var_names if g in out.var_names]
    diff = abs(out[:, hv].X - base[:, hv].X).sum()
    log(f"counts on the {len(hv):,} shared HVG identical to base: {diff == 0} (abs diff {diff:.0f})")
    out.write_h5ad(OUT, compression="gzip")
    log(f"wrote {OUT} {out.shape}")


if __name__ == "__main__":
    main()
