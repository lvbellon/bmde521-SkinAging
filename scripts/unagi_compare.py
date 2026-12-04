"""How well do UNAGI runs agree? (2026-12-03) Gur (A) vs integrated inputs (B0 raw, B1 CellANOVA, B2 scVI-Age), the
integrated runs among themselves, and any control run (e.g. gur_shuffled).
Run with the UNAGI environment: ~/.venvs/unagi/bin/python scripts/unagi_compare.py [runs ...]

Why restricted comparisons: the Gur run uses 2,500 HVG chosen inside Gur, the integrated runs our 3,000 HVG; only 449
genes are shared. A compound / pathway is scored on its target genes PRESENT in the data, so the same name can mean a
different gene set in two runs. Comparable items = compounds whose target genes in the data are identical in both runs;
pathways present in both runs with >= 50% overlap (Jaccard) of their in-data genes.

| Output (results/tables/) | Content |
|---|---|
| unagi_compare.csv | per pair of runs and kind (compounds / pathways): items in each run, comparable items, Spearman of perturbation scores on comparable items, significant (padj < 0.05) in each run among comparable items, overlap of significant items, Jaccard of the top 20 comparable items, and the same for all items without restriction |
| unagi_<run>_compounds_all.csv, unagi_<run>_pathways_all.csv | full rankings (UNAGI stores every testable item, not only the top 50) |
"""
import itertools
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path.home() / "bmde521_data" / "unagi"
TABLES = Path(__file__).resolve().parents[1] / "results" / "tables"
RUNS = sys.argv[1:] or ["gur", "int_raw", "int_cellanova", "int_scviage"]
CHANGE = "0.5"   # same perturbation size as the top-50 tables (run_unagi.py)


def load(run):
    u = pickle.load(open(ROOT / run / f"{run}_4" / "attribute.pkl", "rb"))
    out = {}
    for kind, key, genes_key in [("compounds", "drug_perturbation_score", "data_drug_overlap_genes"),
                                 ("pathways", "pathway_perturbation_score", "data_pathway_overlap_genes")]:
        t = pd.DataFrame(u[key][CHANGE]["overall"]["top_compounds"]).rename(columns={"compound": "item"})
        t["perturbation score"] = t["perturbation score"].astype(float)
        t["pval_adjusted"] = t["pval_adjusted"].astype(float)
        g = u[genes_key]
        t["genes"] = t["item"].map(lambda k: frozenset(str(x).split(":")[0] for x in g.get(k, [])))
        t["rank"] = np.arange(1, len(t) + 1)
        t.drop(columns="genes").to_csv(TABLES / f"unagi_{run}_{kind}_all.csv", index=False)
        out[kind] = t.set_index("item")
    return out


def jac(a, b):
    return len(a & b) / max(len(a | b), 1)


def compare(a, b, kind):
    common = a.index.intersection(b.index)
    if kind == "compounds":
        comp = [i for i in common if a.at[i, "genes"] == b.at[i, "genes"]]
    else:
        comp = [i for i in common if jac(a.at[i, "genes"], b.at[i, "genes"]) >= 0.5]
    row = dict(n_a=len(a), n_b=len(b), n_common_names=len(common), n_comparable=len(comp))
    sa, sb = a.loc[comp], b.loc[comp]
    row["spearman_scores"] = spearmanr(sa["perturbation score"], sb["perturbation score"]).statistic if len(comp) > 2 else np.nan
    sig_a, sig_b = set(sa.index[sa.pval_adjusted < 0.05]), set(sb.index[sb.pval_adjusted < 0.05])
    row.update(sig_a=len(sig_a), sig_b=len(sig_b), sig_both=len(sig_a & sig_b), sig_jaccard=jac(sig_a, sig_b))
    top_a = set(sa.sort_values("rank").index[:20])
    top_b = set(sb.sort_values("rank").index[:20])
    row["top20_jaccard"] = jac(top_a, top_b)
    # unrestricted (names only), for reference
    ua, ub = set(a.index[a.pval_adjusted < 0.05]), set(b.index[b.pval_adjusted < 0.05])
    row.update(all_sig_a=len(ua), all_sig_b=len(ub), all_sig_both=len(ua & ub))
    return row


def main():
    data = {r: load(r) for r in RUNS}
    rows = []
    for r1, r2 in itertools.combinations(RUNS, 2):
        for kind in ("compounds", "pathways"):
            rows.append(dict(run_a=r1, run_b=r2, kind=kind, **compare(data[r1][kind], data[r2][kind], kind)))
    tab = pd.DataFrame(rows)
    name = "unagi_compare.csv" if not sys.argv[1:] else f"unagi_compare_{'_'.join(RUNS)}.csv"
    tab.to_csv(TABLES / name, index=False)
    pd.set_option("display.width", 250)
    print(tab.round(2).to_string(index=False))
    for r in RUNS:
        for kind in ("compounds", "pathways"):
            t = data[r][kind]
            print(f"{r:14s} {kind:9s} testable={len(t):5d} significant={(t.pval_adjusted < 0.05).sum():5d}")


if __name__ == "__main__":
    main()
