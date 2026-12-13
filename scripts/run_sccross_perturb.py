"""Amendment 6, test A (2026-12-09): is scCross's young-vs-old perturbation gene ranking age specific?

Run with the scCross environment (~/.venvs/sccross, Python 3.10, scipy 1.8):
    ~/.venvs/sccross/bin/python scripts/run_sccross_perturb.py train [--smoke]
    ~/.venvs/sccross/bin/python scripts/run_sccross_perturb.py perturb real|shufN [--smoke]

Data: the 15,393 Gur 2022 fibroblasts (53 people), raw counts, as exported for Amendment 5
(~/bmde521_data/semiprofiler/gur_counts.npz, gur_obs.csv, gur_genes.csv). 2,000 HVG (seurat_v3, on counts).

Model: scCross trained ONCE on these cells, RNA only (one domain, "NB" likelihood, counts layer, use_rep = 100 PCs),
default fit_SCCROSS settings. The model never sees age, so the same model serves every label set.
scCross expects 50 extra "MNN prior" columns after the representation; its prior loss only links PAIRS of domains, so
with one domain those columns are unused. We fill them with the cells' first 50 PCs (setup deviation, logged).

Perturbation: scCross's own perturbation_difGenes logic (sccross/models/sccross.py), perturbing the OLD cells
(>= 60) towards the YOUNG cells (< 40): for each gene, the old cells' counts of that gene are x 1.5 ("up") or x 0.5
("down"), the old cells are re-normalised, log1p, scaled and re-PCA'd (100 PCs), encoded, and the score is
mean cosine distance(old, young) before minus after. Two fixes, both logged: (1) the built-in function re-appends the 5 gene-set PCs but
not the 50 prior columns, which breaks the input size, so we append both; (2) we encode with the latent mean
(encode_data) instead of a random sample, so repeated runs are deterministic.

Label sets: "real" = true age groups; "shufN" = age groups (young / middle / old) permuted across PEOPLE within sex
(seed N), so each sex keeps its number of young, middle and old people. Scored by scripts/score_sccross_perturb.py.
Genes perturbed: the top 500 HVG by seurat_v3 rank (pre-registered, for run time).
"""
import argparse
import json
import os
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch

import sccross

SRC = Path.home() / "bmde521_data" / "semiprofiler"
OUT = Path.home() / "bmde521_data" / "sccross"
N_HVG, N_PCS, N_PRIOR, N_GENES = 2000, 100, 50, 500


def load(smoke):
    X = sp.load_npz(SRC / "gur_counts.npz").tocsr().astype(np.float32)
    obs = pd.read_csv(SRC / "gur_obs.csv", index_col=0)
    genes = pd.read_csv(SRC / "gur_genes.csv", index_col=0).index.astype(str)
    a = ad.AnnData(X, obs=obs)
    a.var_names = genes
    a.var_names_make_unique()
    if smoke:
        a = a[np.random.default_rng(0).choice(a.n_obs, 3000, replace=False)].copy()
    return a


def pca_rep(a):
    b = a.copy()
    sc.pp.normalize_total(b)
    sc.pp.log1p(b)
    sc.pp.scale(b)
    sc.tl.pca(b, n_comps=N_PCS, svd_solver="arpack", random_state=0)
    return b.obsm["X_pca"]


def train(args):
    d = OUT / ("gur_smoke" if args.smoke else "gur")
    d.mkdir(parents=True, exist_ok=True)
    a = load(args.smoke)
    sc.pp.highly_variable_genes(a, n_top_genes=N_HVG, flavor="seurat_v3")
    a = a[:, a.var.highly_variable].copy()
    a.layers["counts"] = a.X.copy()
    pcs = pca_rep(a)
    a.obsm["X_pca"] = pcs
    a.obs["domain"] = "scRNA-seq"
    sccross.models.configure_dataset(a, "NB", use_highly_variable=True, use_layer="counts", use_rep="X_pca")
    # configure_dataset (use_gs=True) appends 5 gene-set PCs -> 105 columns. As in the scCross tutorials, the 50 prior
    # columns are appended AFTER configure_dataset (mnn_prior does this); with one domain they are unused: first 50 PCs
    a.obsm["X_pca"] = np.concatenate([a.obsm["X_pca"], pcs[:, :N_PRIOR]], axis=1)
    torch.manual_seed(0)
    t = time.time()
    fit = {"directory": str(d / "train")}
    if args.smoke:
        fit["max_epochs"] = 5
    cross = sccross.models.fit_SCCROSS({"rna": a}, fit_kws=fit)
    cross.save(str(d / "cross.dill"))
    a.obsm["X_cross"] = cross.encode_data("rna", a)
    a.write_h5ad(d / "gur_sccross.h5ad")
    json.dump({"cells": a.n_obs, "genes": a.n_vars, "train_seconds": round(time.time() - t),
               "prior_columns": "first 50 PCs (unused with one domain)"}, open(d / "train.json", "w"), indent=1)
    print("TRAINED", a.shape, round(time.time() - t), "s")


def labels(obs, which):
    people = obs.drop_duplicates("person").set_index("person")[["sex", "age_group"]]
    if which == "real":
        grp = people.age_group
    else:
        rng = np.random.default_rng(int(which[4:]))
        grp = people.age_group.copy()
        for s, idx in people.groupby("sex").groups.items():
            grp.loc[idx] = rng.permutation(people.loc[idx, "age_group"].values)
    return obs.person.map(grp).values


def unit_sum(z):
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    return z.sum(0), len(z)


def mean_cos_dist(s1, s2):
    (v1, n1), (v2, n2) = s1, s2
    return 1.0 - float(v1 @ v2) / (n1 * n2)


def perturb(args):
    d = OUT / ("gur_smoke" if args.smoke else "gur")
    cross = sccross.models.load_model(str(d / "cross.dill"))
    a = ad.read_h5ad(d / "gur_sccross.h5ad")
    grp = labels(a.obs, args.which)
    old, young = a[grp == "old"].copy(), a[grp == "young"].copy()
    young_s = unit_sum(young.obsm["X_cross"])
    cos_o = mean_cos_dist(unit_sum(old.obsm["X_cross"]), young_s)
    hv = a.var.sort_values("highly_variable_rank").index[: (20 if args.smoke else N_GENES)]
    base = old.layers["counts"]
    base = base.toarray() if sp.issparse(base) else np.asarray(base)
    prior = old.obsm["X_pca"][:, N_PCS:]  # 5 gene-set PCs + 50 prior columns, kept from the unperturbed cells
    rows, t = [], time.time()
    for i, g in enumerate(hv):
        j = a.var_names.get_loc(g)
        out = {"gene": g}
        for name, f in (("up", 1.5), ("down", 0.5)):
            u = old.copy()
            x = base.copy()
            x[:, j] *= f
            u.X = x
            u.layers["counts"] = x
            u.obsm["X_pca"] = np.concatenate([pca_rep(u), prior], axis=1)
            z = cross.encode_data("rna", u)
            out[name] = cos_o - mean_cos_dist(unit_sum(z), young_s)
        rows.append(out)
        if i == 0 or (i + 1) % 50 == 0:
            print(f"{args.which} gene {i + 1}/{len(hv)} {time.time() - t:.0f}s", flush=True)
    sd = d / "scores"
    sd.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(sd / f"{args.which}.csv", index=False)
    print("DONE", args.which, "old cells", len(old), "young cells", len(young), f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["train", "perturb"])
    p.add_argument("which", nargs="?", default="real")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    OUT.mkdir(parents=True, exist_ok=True)
    os.chdir(OUT)  # scCross reads its gene sets from ./gene_sets (copied from the scCross repository)
    (train if args.step == "train" else perturb)(args)
