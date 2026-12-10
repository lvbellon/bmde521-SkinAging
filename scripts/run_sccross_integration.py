"""Amendment 6, test C (pre-registered 2026-12-09): does scCross integration keep donor age? Off-label (one modality).

Run with the scCross environment: ~/.venvs/sccross/bin/python scripts/run_sccross_integration.py [--smoke] [--seeds 0]
| Setting | Value |
|---|---|
| Data | config.GUR_DATA: the same 86,522 cells, 3,000 HVG, raw counts as every method in Table 2 (read as plain arrays: the scCross environment has an old anndata, so obs columns are rebuilt) |
| Model | scCross, one RNA domain, dataset = decoder batch covariate (use_batch), NB likelihood, counts layer; input 100 PCs (+ 5 gene-set PCs added by configure_dataset) + 50 prior columns (unused with one domain, filled with the first 50 PCs, as in test A); default fit_SCCROSS |
| Embedding | scCross latent (fixed at 50-d): primary = first 10 PCs (embeddings_gur/sccross_int_d10[_s<k>]); secondary = all 50 (sccross_int_d50[_s<k>]) |
Scored by scripts/gur_person_ci.py (families "scCross (integration, 10 PCs)" and "scCross (integration, 50-d)").
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch

import sccross

PROC = Path.home() / "bmde521_data" / "processed"
DATA, EMB = PROC / "combined_hvg_gur.h5ad", PROC / "embeddings_gur"
OUT = Path.home() / "bmde521_data" / "sccross"


def load():
    """Read X, var names, obs names and dataset with h5py (the file was written by a newer anndata)."""
    with h5py.File(DATA, "r") as f:
        Xg = f["X"]
        X = sp.csr_matrix((Xg["data"][:], Xg["indices"][:], Xg["indptr"][:]), shape=tuple(Xg.attrs["shape"]))
        def col(group, name):
            d = group[name]
            if isinstance(d, h5py.Group):
                if d.attrs.get("encoding-type") == "categorical":
                    return col(d, "categories")[d["codes"][:]]
                return d["values"][:].astype(str)     # nullable-string-array
            return d[:].astype(str)
        obs_names = col(f["obs"], f["obs"].attrs["_index"])
        var_names = col(f["var"], f["var"].attrs["_index"])
        dataset = col(f["obs"], "dataset")
    a = ad.AnnData(X.astype(np.float32), obs=pd.DataFrame({"dataset": dataset}, index=obs_names),
                   var=pd.DataFrame(index=var_names))
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    os.chdir(OUT)  # scCross reads ./gene_sets
    base = load()
    if args.smoke:
        base = base[np.random.default_rng(0).choice(base.n_obs, 4000, replace=False)].copy()
    print("cells", base.n_obs, "genes", base.n_vars, "datasets", base.obs.dataset.nunique(), flush=True)
    for k in args.seeds:
        t = time.time()
        a = base.copy()
        a.obs["dataset"] = a.obs.dataset.astype("category")
        a.var["highly_variable"] = True
        a.layers["counts"] = a.X.copy()
        b = a.copy()
        sc.pp.normalize_total(b)
        sc.pp.log1p(b)
        sc.pp.scale(b, max_value=10)
        sc.tl.pca(b, n_comps=100, svd_solver="arpack", random_state=k)
        pcs = b.obsm["X_pca"]
        a.obsm["X_pca"] = pcs
        a.obs["domain"] = "scRNA-seq"
        sccross.models.configure_dataset(a, "NB", use_highly_variable=True, use_layer="counts", use_rep="X_pca",
                                         use_batch="dataset")
        a.obsm["X_pca"] = np.concatenate([a.obsm["X_pca"], pcs[:, :50]], axis=1)
        torch.manual_seed(k)
        np.random.seed(k)
        fit = {"directory": str(OUT / f"integration_s{k}" / "train")}
        if args.smoke:
            fit["max_epochs"] = 3
        cross = sccross.models.fit_SCCROSS({"rna": a}, fit_kws=fit)
        z = cross.encode_data("rna", a)
        zc = z - z.mean(0)            # PCA by numpy SVD (sklearn's randomized SVD crashes with scipy 1.8 here)
        u_, s_, _ = np.linalg.svd(zc, full_matrices=False)
        z10 = u_[:, :10] * s_[:10]
        suf = (f"_s{k}" if k else "") + ("_smoke" if args.smoke else "")
        for name, m in ((f"sccross_int_d10{suf}", z10), (f"sccross_int_d50{suf}", z)):
            np.save(EMB / f"{name}.npy", np.asarray(m, dtype=np.float32))
            np.save(EMB / f"{name}.obs_names.npy", np.asarray(a.obs_names, dtype=str))
            (EMB / f"{name}.json").write_text(json.dumps({"method": name, "seed": k, "seconds": round(time.time() - t),
                                                         "note": "scCross one RNA domain, dataset as batch"}))
        print(time.strftime("%H:%M:%S"), f"scCross integration seed {k}: {round(time.time() - t)}s", flush=True)


if __name__ == "__main__":
    main()
