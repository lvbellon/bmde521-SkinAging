"""Shuffled-age null for the ageing-marker and pathway evidence (2026-12-07; completes run_markers_pathways.py).

run_markers_pathways.py reports marker overlap and GSEA per method on Gur person pseudobulks, but without a negative
control: an NES of 3 or an overlap of 18 means little until we know what random ages give on the same data. Gur ages
never enter any training (age loss mask = 0), so the null needs no retraining: permute the 53 person ages WITHIN SEX,
recompute the per-gene age t (expr ~ age + sex) for every method, and score again.

| Metric (per method) | Definition | Calibrated as |
|---|---|---|
| agreement | Spearman of gene age t with Gur alone (reference gets the same shuffled ages) | real vs shuffled, z and p |
| top-200 overlap | count of a gene set in the 200 genes with largest abs(t) | real vs shuffled |
| set score | mean of standardised t (t - mean) / sd over the genes of a set: signed, + = up with age | real vs shuffled, two-sided |
| direction | set score(GTEx Up) - set score(GTEx Down), for 70-79 and 60-69: + = ageing direction right | real vs shuffled |

The p-value is a sample-label (person) permutation, so it accounts for gene-gene correlation, unlike GSEA's gene-set
permutation FDR in run_markers_pathways.py.

Input: <data>/processed/markers_pseudobulk.pkl (run_markers_pathways.py --save-pseudobulk).
Outputs (results/tables/): markers_null.csv (one row per method x metric), markers_null_summary.csv (seeds pooled).
Usage: python scripts/markers_null.py [--shuffles 200]
"""
import argparse
import importlib.util
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

_spec = importlib.util.spec_from_file_location("mp", Path(__file__).with_name("run_markers_pathways.py"))
mp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mp)
T = config.TABLE_DIR
REF = "Gur alone (reference)"
PANEL = ["GTEx Skin 20-29 vs 70-79 Up", "GTEx Skin 20-29 vs 70-79 Down", "GTEx Skin 20-29 vs 60-69 Up",
         "GTEx Skin 20-29 vs 60-69 Down", "SenMayo", "GenAge (human)", "KEGG: Cellular senescence",
         "Reactome: Cellular Senescence", "Reactome: Senescence-Associated Secretory Phenotype (SASP)",
         "Hallmark: TNF-alpha Signaling via NF-kB", "Hallmark: Inflammatory Response",
         "Hallmark: Interferon Alpha Response", "Hallmark: Interferon Gamma Response", "Hallmark: Angiogenesis",
         "Hallmark: Epithelial Mesenchymal Transition"]


def t_matrix(pbs, info, ages, genes):
    """Gene age t per method for one age vector (age + sex design, as age_t in run_markers_pathways.py)."""
    X = np.column_stack([np.ones(len(info)), ages, (info.sex.values == "female")]).astype(float)
    XtXi = np.linalg.pinv(X.T @ X)
    out = {}
    for name, pb in pbs.items():
        Y = pb.loc[info.index, genes].values
        beta = XtXi @ X.T @ Y
        res = Y - X @ beta
        se = np.sqrt((res ** 2).sum(0) / (len(info) - 3) * XtXi[1, 1])
        out[name] = pd.Series(beta[1] / np.where(se > 0, se, np.nan), index=genes)
    return out


def metrics(ts, sets):
    ref = ts[REF].dropna()
    top_ref = set(ref.abs().sort_values(ascending=False).index[:mp.TOP])
    rows = {}
    for name, t in ts.items():
        t = t.dropna()
        z = (t - t.mean()) / t.std()
        top = set(t.abs().sort_values(ascending=False).index[:mp.TOP])
        r = {}
        if name != REF:
            sh = t.index.intersection(ref.index)
            r["agreement: Spearman with Gur alone"] = spearmanr(t[sh], ref[sh]).statistic
            r["agreement: top-200 overlap with Gur alone"] = len(top & top_ref)
        for s in PANEL:
            g = [x for x in sets[s] if x in z.index]
            r[f"set score: {s}"] = z[g].mean()
            if s.startswith("GTEx") or s in ("SenMayo", "GenAge (human)"):
                r[f"top-200 overlap: {s}"] = len(top & set(g))
        for yrs in ("70-79", "60-69"):
            r[f"direction: GTEx {yrs} Up - Down"] = (r[f"set score: GTEx Skin 20-29 vs {yrs} Up"]
                                                     - r[f"set score: GTEx Skin 20-29 vs {yrs} Down"])
        rows[name] = r
    return rows


def within_sex_perm(info, rng):
    a = info.age.copy()
    for _, idx in info.groupby("sex").groups.items():
        a.loc[idx] = rng.permutation(info.age.loc[idx].values)
    return a.values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shuffles", type=int, default=200)
    args = ap.parse_args()
    with open(mp.PB_CACHE, "rb") as fh:
        c = pickle.load(fh)
    pbs, info, genes = c["pbs"], c["info"], c["genes"]
    sets = {k: v for k, v in mp.gene_sets().items() if k in PANEL}
    missing = [s for s in PANEL if s not in sets]
    assert not missing, f"gene sets not found: {missing}"
    rng = np.random.default_rng(config.SEED + 6000)
    real = metrics(t_matrix(pbs, info, info.age.values, genes), sets)
    null = [metrics(t_matrix(pbs, info, within_sex_perm(info, rng), genes), sets) for _ in range(args.shuffles)]
    rows = []
    for name, r in real.items():
        for k, v in r.items():
            nl = np.array([n[name][k] for n in null], dtype=float)
            sd = nl.std()
            two_sided = not k.startswith(("agreement", "top-200"))     # overlaps / agreement: one-sided (higher)
            if two_sided:
                p = (1 + np.sum(np.abs(nl - nl.mean()) >= abs(v - nl.mean()))) / (1 + len(nl))
            else:
                p = (1 + np.sum(nl >= v)) / (1 + len(nl))
            rows.append(dict(method=name, metric=k, real=v, null_mean=nl.mean(), null_sd=sd,
                             z=(v - nl.mean()) / sd if sd > 0 else np.nan, p=p, n_null=len(nl)))
    d = pd.DataFrame(rows)
    d.to_csv(T / "markers_null.csv", index=False)
    d["family"] = d.method.str.replace(r" \(seed \d\)", "", regex=True)
    summ = d.groupby(["family", "metric"], sort=False).agg(real=("real", "mean"), null_mean=("null_mean", "mean"),
                                                           z=("z", "mean"), p_max=("p", "max"),
                                                           n_seeds=("p", "size")).reset_index()
    summ.to_csv(T / "markers_null_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(summ.pivot_table(index="metric", columns="family", values="z", sort=False).round(1).to_string())
    print()
    print(summ.pivot_table(index="metric", columns="family", values="p_max", sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
