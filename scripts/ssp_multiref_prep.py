"""Phase 2 M, step 1 (skin-main env): export the 4 Skin Explorer reference women and the re-centring vector.
docs/p2_ssp_multiref_preregistration.md. The scSemiProfiler env has an old anndata, so data pass as npz/csv.

Output (~/bmde521_data/semiprofiler/multiref/): ref_counts.npz (normalised to 1e4 over all genes, the 1,985 genes),
ref_obs.csv (cell, sample_ids), ref_pb.csv (mean normalised profile per reference), center.csv (per-gene mean of
log1p person pseudobulks over Skin Explorer fibroblast donors with >= 50 cells), refs.csv.
"""
import glob
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

H = Path.home() / "bmde521_data"
RAW = H / "raw" / "h5ad formatted datasets"
OUT = H / "semiprofiler" / "multiref"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    genes = ad.read_h5ad(H / "semiprofiler" / "gtex_fibro_bulk.h5ad").var_names.astype(str)
    fo = ad.read_h5ad(H / "processed" / "combined_hvg_gur_fibro.h5ad", backed="r").obs
    fo = fo[fo.dataset.astype(str) != "Gur_2022_external"]
    d = fo.groupby("donor_key", observed=True).agg(n=("dataset", "size"), age=("age_used", "first"),
                                                   sex=("sex", "first"))
    cand = d[(d.n >= 150) & (d.sex.astype(str) == "female")]
    young = cand[cand.age < 40].sort_values("n", ascending=False).head(2)
    old = cand[cand.age >= 60].sort_values("n", ascending=False).head(2)
    refs = pd.concat([young.assign(group="young"), old.assign(group="old")])
    assert len(refs) == 4, refs
    refs.to_csv(OUT / "refs.csv")
    print(refs, flush=True)
    keep_donors = set(d.index[d.n >= 50])
    cells = set(fo.index[fo.donor_key.astype(str).isin(keep_donors)])
    pbs, rc, ro = {}, [], []
    for f in sorted(glob.glob(str(RAW / "adata_*.h5ad"))):
        a = ad.read_h5ad(f, backed="r")
        sel = np.where(a.obs_names.isin(cells))[0]
        if len(sel) == 0:
            continue
        X = a.layers["raw_counts"][sel]
        X = sp.csr_matrix(X, dtype=np.float64)
        s = np.asarray(X.sum(1)).ravel()
        s[s == 0] = 1
        X = sp.diags(1e4 / s) @ X
        gi = pd.Index(a.var_names.astype(str)).get_indexer(genes)
        Y = np.zeros((X.shape[0], len(genes)))
        ok = gi >= 0
        Y[:, ok] = np.asarray(X[:, gi[ok]].todense())
        dk = fo.loc[a.obs_names[sel], "donor_key"].astype(str).values
        for k in np.unique(dk):
            m = dk == k
            pbs[k] = Y[m].mean(0)
            if k in refs.index:
                rc.append(sp.csr_matrix(Y[m]))
                ro.append(pd.DataFrame({"sample_ids": k}, index=a.obs_names[sel][m]))
        print(Path(f).name, len(sel), flush=True)
    pb = pd.DataFrame(pbs, index=genes).T
    pd.Series(np.log1p(pb).mean(0).values, index=genes).to_csv(OUT / "center.csv")
    pb.loc[refs.index].to_csv(OUT / "ref_pb.csv")
    sp.save_npz(OUT / "ref_counts.npz", sp.vstack(rc).tocsr())
    pd.concat(ro).to_csv(OUT / "ref_obs.csv")
    print("donors in centre", len(pb), "ref cells", sum(x.shape[0] for x in rc), flush=True)


if __name__ == "__main__":
    main()
