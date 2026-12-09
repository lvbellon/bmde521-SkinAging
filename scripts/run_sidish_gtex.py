"""Amendment 4 (pre-registered 2026-12-09 in the outline doc): SIDISH maps GTEx bulk ages onto Gur fibroblasts.

SIDISH (Ding lab) learns a Cox model on bulk samples and scores single cells with it. Off-label use: duration =
90 - GTEx age-bin midpoint, every event observed, so a higher hazard = "older-like". Gur ages are never used here
(only by score_sidish_gtex.py, afterwards, to score the person-level result).

| Item | Choice |
|---|---|
| cells | all Gur fibroblasts in combined_full_gur.h5ad (raw counts) |
| genes | 3,000 HVGs on Gur counts alone (seurat_v3), kept if also in GTEx |
| scale | bulk and cells: total count to 10,000, then log1p |
| bulk | GTEx v8 gene reads: "fibro" = cultured fibroblasts (primary), "skin" = sun-exposed lower leg (secondary) |
| settings | SIDISH tutorial values, CPU |

Output: ~/bmde521_data/sidish/<bulk>_s<seed>/cells.csv (cell, person, risk_value, SIDISH) and run.json (C-index).
Run with ~/.venvs/sidish/bin/python. Usage: python scripts/run_sidish_gtex.py --bulk fibro --seed 0
"""
import argparse
import json
import os
import random
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import torch

DATA = Path.home() / "bmde521_data"
GT = DATA / "external" / "gtex"
OUT = DATA / "sidish"
BULK = {"fibro": "gene_reads_2017-06-05_v8_cells_cultured_fibroblasts.gct.gz",
        "skin": "gene_reads_2017-06-05_v8_skin_sun_exposed_lower_leg.gct.gz"}


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    random.seed(s)
    os.environ["PYTHONHASHSEED"] = str(s)


def gur_cells():
    a = ad.read_h5ad(DATA / "processed" / "combined_full_gur.h5ad", backed="r")
    m = (a.obs.dataset.astype(str) == "Gur_2022_external").values
    g = a[m].to_memory()
    person = pd.read_csv(DATA / "processed" / "gur_sample_person.csv").set_index("sample").person
    g.obs["person"] = g.obs.donor_id.astype(str).map(person).values
    assert g.obs.person.notna().all()
    g.obs = g.obs[["person", "cell_type"]].copy()   # ages and sex dropped on purpose
    sc.pp.highly_variable_genes(g, n_top_genes=3000, flavor="seurat_v3")
    return g


def gtex(kind, genes):
    X = pd.read_csv(GT / BULK[kind], sep="\t", skiprows=2).drop(columns=["id", "Name"])
    X = X.groupby("Description").sum()                      # gene symbols, duplicates summed
    X = X.T                                                 # samples x genes
    X = np.log1p(X.div(X.sum(axis=1), axis=0) * 1e4)        # same scale as the cells, over all genes
    ph = pd.read_csv(GT / "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt", sep="\t").set_index("SUBJID")
    subj = X.index.str.split("-").str[:2].str.join("-")
    age = ph.loc[subj, "AGE"].str[:2].astype(float).values + 4.5
    surv = pd.DataFrame({"duration": 90 - age, "event": 1}, index=X.index)
    return X[[c for c in genes if c in X.columns]], surv


def patch_threshold():
    """SIDISH sets the high-risk cut at the 95th percentile of a distribution fitted to the cell hazards. On our data
    that cut can sit above every cell (zero high-risk cells), which crashes the next step. Fallback, used only then:
    the empirical 95th percentile of the cell hazards. Logged as FALLBACK. The primary score (mean risk) is unaffected
    except through SIDISH's cell re-weighting."""
    from SIDISH.Utils import Utils
    orig = Utils.getWeightVector

    def wrapped(patients, adata, model, percentile, device, distribution="default", dist=None):
        scores, a, pc, pmax, pmin, d = orig(patients, adata, model, percentile, device, distribution, dist)
        # SIDISH stores torch tensors in obs; h5ad cannot save them
        a.obs["risk_value"] = np.asarray(a.obs["risk_value"].tolist(), dtype=float)
        a.obs["SIDISH_value"] = np.asarray(a.obs["SIDISH_value"].tolist(), dtype=int)
        k = int(a.obs.SIDISH_value.sum())
        if k == 0 or k == a.n_obs:
            risk = a.obs.risk_value.values.astype(float)
            cut = float(np.quantile(risk, percentile))
            hi = (risk >= cut).astype(int)
            a.obs["SIDISH_value"] = hi
            a.obs["SIDISH"] = np.where(hi == 1, "h", "b")
            print(f"FALLBACK threshold: fitted cut labelled {k} cells; empirical cut {cut:.4f} labels {hi.sum()}")
            pc = np.float64(cut)
        return scores, a, pc, pmax, pmin, d

    Utils.getWeightVector = staticmethod(wrapped)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bulk", choices=list(BULK), default="fibro")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = OUT / f"{args.bulk}_s{args.seed}"
    if (out / "cells.csv").exists():
        print("done already:", out)
        return
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    from SIDISH import SIDISH as sidish
    from SIDISH.SIDISH import preprocess
    patch_threshold()
    ad.settings.allow_write_nullable_strings = True
    _write = ad.AnnData.write_h5ad

    def safe_write(self, *a, **k):                      # SIDISH's own h5ad copy is optional; never lose a run to it
        try:
            _write(self, *a, **k)
        except Exception as e:  # noqa: BLE001
            print("WARNING: SIDISH h5ad not written:", str(e)[:120])
    ad.AnnData.write_h5ad = safe_write

    g = gur_cells()
    hvg = g.var_names[g.var.highly_variable].tolist()
    bulk, surv = gtex(args.bulk, hvg)
    sc.pp.normalize_total(g, target_sum=1e4)
    sc.pp.log1p(g)
    g = g[:, bulk.columns].copy()
    g.X = np.asarray(g.X.todense() if hasattr(g.X, "todense") else g.X, dtype=np.float32)
    print(f"cells {g.n_obs}, genes {g.n_vars}, bulk samples {len(bulk)}")

    adata, bulk_m = preprocess(g, bulk, surv, patient_id="person", celltype_name="cell_type", processed=True,
                               survival_="duration", status="event")
    sdh = sidish(adata, bulk_m, "cpu", seed=args.seed)
    sdh.init_Phase1(225, 20, 32, [512, 128], 256, "Adam", 1.0e-4, 1e-4, 0)
    sdh.init_Phase2(500, 128, 1e-4, 0, 0.2, 256)
    res = sdh.train(5, 0.95, 30, str(out) + "/", distribution_fit="fitted")

    cells = pd.DataFrame({"person": res.obs.person.values, "risk_value": res.obs.risk_value.values,
                          "SIDISH": res.obs.SIDISH.values}, index=res.obs_names)
    cells.to_csv(out / "cells.csv")
    info = {"bulk": args.bulk, "seed": args.seed, "n_cells": int(g.n_obs), "n_genes": int(g.n_vars),
            "n_bulk": int(len(bulk)), "test_ci": [float(np.asarray(c).mean()) for c in sdh.test_ci_Cox],
            "train_ci": [float(np.asarray(c).mean()) for c in sdh.train_ci_Cox]}
    (out / "run.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
