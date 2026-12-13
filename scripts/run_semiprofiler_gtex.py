"""Amendment 5 (pre-registered 2026-12-09 in the outline doc): scSemiProfiler generates single cells for GTEx donors.

One real reference person (the Gur woman aged 40-59 with the most cells) is adjusted to match the bulk of each target:
25 young (20-39) and 25 old (60-79) GTEx women, cultured fibroblasts, drawn at random (seed 0). Gur ages are not used
except to pick a middle-aged reference.

| Step | Choice |
|---|---|
| genes | 2,000 HVGs on Gur counts (seurat_v3), kept if in GTEx |
| scale | counts -> total 1e4 over all genes -> subset to the genes (bulk rows and reference cells alike) |
| platform | GTEx log1p values re-centred per gene to the mean of Gur person pseudobulks (same scale), then expm1 |
| bulk file | row 0 = reference pseudobulk, rows 1..50 = GTEx targets; initsetup(normed, not logged, no gene selection, batch 1) |
| inference | scprocess (tutorial settings) on the reference cells, then tgtinfer(bulktype="real") per target, tutorial epochs |

Output: ~/bmde521_data/semiprofiler/gtex_fibro/ (scSemiProfiler project) + targets.csv (sample, age bin, group).
Run with ~/.venvs/ssp/bin/python from any folder. Usage: python scripts/run_semiprofiler_gtex.py [--smoke]
"""
import argparse
import os
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

DATA = Path.home() / "bmde521_data"
GT = DATA / "external" / "gtex"
OUT = DATA / "semiprofiler"
SSP = Path("/private/tmp/claude-501/s/853470122724/scratchpad/ssp")   # scSemiProfiler checkout (gene sets)
N_PER = 25


def norm1e4(X):
    s = np.asarray(X.sum(axis=1)).ravel()
    s[s == 0] = 1
    return sp.diags(1e4 / s) @ X if sp.issparse(X) else X / s[:, None] * 1e4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="2 targets, few epochs: check that it runs")
    args = ap.parse_args()
    name = "gtex_fibro_smoke" if args.smoke else "gtex_fibro"
    OUT.mkdir(parents=True, exist_ok=True)
    os.chdir(OUT)
    if not Path("genesets").exists():
        os.symlink(SSP / "genesets", "genesets")
    import scSemiProfiler as semi
    import scvi.model._utils as su                       # scSemiProfiler passes device="cpu" as use_gpu; old scvi
    _orig = su.parse_use_gpu_arg                         # only parses "cuda:N", so map "cpu" to no GPU
    su.parse_use_gpu_arg = lambda use_gpu=None, return_device=True: _orig(False if use_gpu == "cpu" else use_gpu,
                                                                          return_device=return_device)

    # Gur cells
    # exported once by the skin-main env (this env's old anndata cannot read the newer h5ad): counts + person table
    g = ad.AnnData(sp.load_npz(OUT / "gur_counts.npz").tocsr().astype(np.float32),
                   obs=pd.read_csv(OUT / "gur_obs.csv", index_col=0),
                   var=pd.DataFrame(index=pd.read_csv(OUT / "gur_genes.csv").iloc[:, 0].astype(str).values))
    lab = g.obs.groupby("person").agg(sex=("sex", "first"), grp=("age_group", "first"), n=("sex", "size"))
    ref = lab[(lab.sex == "female") & (lab.grp == "middle")].n.idxmax()
    hv = sc.pp.highly_variable_genes(g, n_top_genes=2000, flavor="seurat_v3", inplace=False)
    hvg = g.var_names[hv.highly_variable.values]

    # GTEx cultured fibroblasts, women
    X = pd.read_csv(GT / "gene_reads_2017-06-05_v8_cells_cultured_fibroblasts.gct.gz", sep="\t", skiprows=2)
    X = X.drop(columns=["id", "Name"]).groupby("Description").sum().T
    ph = pd.read_csv(GT / "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt", sep="\t").set_index("SUBJID")
    subj = X.index.str.split("-").str[:2].str.join("-")
    meta = pd.DataFrame({"sex": ph.loc[subj, "SEX"].values, "age": ph.loc[subj, "AGE"].values}, index=X.index)
    meta = meta[meta.sex == 2]
    rng = np.random.default_rng(0)
    young = meta.index[meta.age.isin(["20-29", "30-39"])].values
    old = meta.index[meta.age.isin(["60-69", "70-79"])].values
    young = rng.choice(young, min(N_PER, len(young)), replace=False)
    old = rng.choice(old, min(N_PER, len(old)), replace=False)
    tg = pd.DataFrame({"sample": np.r_[young, old], "group": ["young"] * len(young) + ["old"] * len(old)})
    tg["age_bin"] = meta.loc[tg["sample"], "age"].values
    if args.smoke:
        tg = tg.iloc[[0, -1]]
    genes = [x for x in hvg if x in X.columns]
    print(f"reference {ref} ({lab.loc[ref, 'n']} cells); targets {len(tg)}; genes {len(genes)}", flush=True)

    gx = norm1e4(X.loc[tg["sample"]].values.astype(float))
    gx = pd.DataFrame(gx, index=tg["sample"], columns=X.columns)[genes]
    cn = norm1e4(g.X.tocsr().astype(np.float64))
    cn = ad.AnnData(cn, obs=g.obs[["person"]].copy(), var=pd.DataFrame(index=g.var_names))[:, genes].copy()
    P = pd.get_dummies(cn.obs.person).astype(float)
    pb = pd.DataFrame(np.asarray((sp.csr_matrix(P.values.T) @ cn.X).todense()) / P.values.sum(0)[:, None],
                      index=P.columns, columns=genes)          # mean normalised profile per person
    lg = np.log1p(gx)
    lg = lg - lg.mean(0) + np.log1p(pb).mean(0)                # platform re-centring per gene
    tgt = np.expm1(lg).clip(lower=0)

    bulk = ad.AnnData(np.vstack([pb.loc[[ref]].values, tgt.values]).astype(np.float32),
                      obs=pd.DataFrame({"sample_ids": [ref] + list(tg["sample"])}), var=pd.DataFrame(index=genes))
    bulk.obs.index = bulk.obs.index.astype(str)
    if Path(name).exists():
        print("project exists, reusing:", name)
    else:
        bulk.write_h5ad(f"{name}_bulk.h5ad")
        semi.initsetup(name, f"{name}_bulk.h5ad", logged=False, normed=True, geneselection=False, batch=1)
        rs = cn[cn.obs.person == ref].copy()
        rs.X = np.asarray(rs.X.todense()) if sp.issparse(rs.X) else rs.X
        rs.obs["sample_ids"] = ref
        rs.write_h5ad(f"{name}/representative_sc.h5ad")
        semi.scprocess(name=name, singlecell=f"{name}/representative_sc.h5ad", normed=True, logged=False,
                       cellfilter=False, threshold=1e-3, geneset=True, weight=0.5, k=15)
    tg.to_csv(f"{name}/targets.csv", index=False)
    ep = dict(pretrain1vae=5, pretrain1gan=5, pretrain2vae=5, pretrain2gan=5, inferepochs=5) if args.smoke else {}
    for i, s in enumerate(tg["sample"], start=1):
        if any(f.endswith(f"_to_{s}.npy") for f in os.listdir(name + "/inferreddata")) if Path(name + "/inferreddata").exists() else False:
            continue
        t = time.time()
        semi.tgtinfer(name=name, representative=0, target=i, bulktype="real", device="cpu", **ep)
        print(f"TARGET {i}/{len(tg)} {s} done in {time.time() - t:.0f}s", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
