"""Does UNAGI's perturbation output depend on the age labels? (2026-12-04) Real Gur run (A) vs the same cells with
donor stages permuted (gur_shuffled), plus how much the scores follow gene-set size (number of in-data genes).
Run with the UNAGI environment: ~/.venvs/unagi/bin/python scripts/unagi_label_check.py

Output: results/tables/unagi_label_dependence.csv, one row per run pair and kind (compounds / pathways) with
- spearman_scores: rank correlation of perturbation scores, real vs shuffled;
- partial_spearman_size: the same after removing gene-set size (ranks regressed linearly on size rank);
- rho_score_size_real / _shuffled: rank correlation of score with gene-set size;
- same_drug_regulation, same_idrem_suggestion: share of items with identical output columns.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path.home() / "bmde521_data" / "unagi"
TABLES = Path(__file__).resolve().parents[1] / "results" / "tables"
KINDS = [("compounds", "drug_perturbation_score", "data_drug_overlap_genes"),
         ("pathways", "pathway_perturbation_score", "data_pathway_overlap_genes")]


def load(run, key, genes_key):
    u = pickle.load(open(ROOT / run / f"{run}_4" / "attribute.pkl", "rb"))
    t = pd.DataFrame(u[key]["0.5"]["overall"]["top_compounds"]).set_index("compound")
    t["n_genes"] = [len(u[genes_key].get(k, [])) for k in t.index]
    t["score"] = t["perturbation score"].astype(float)
    return t


def residual(y, x):
    return y - np.polyval(np.polyfit(x, y, 1), x)


def main(real="gur", shuffled="gur_shuffled"):
    rows = []
    for kind, key, gk in KINDS:
        a = load(real, key, gk)
        b = load(shuffled, key, gk).loc[a.index]
        ra, rb, rn = rankdata(a.score), rankdata(b.score), rankdata(a.n_genes)
        rows.append(dict(
            run_real=real, run_shuffled=shuffled, kind=kind, n_items=len(a),
            spearman_scores=spearmanr(a.score, b.score).statistic,
            partial_spearman_size=spearmanr(residual(ra, rn), residual(rb, rn)).statistic,
            rho_score_size_real=spearmanr(a.score, a.n_genes).statistic,
            rho_score_size_shuffled=spearmanr(b.score, b.n_genes).statistic,
            sig_real=int((a.pval_adjusted.astype(float) < 0.05).sum()),
            sig_shuffled=int((b.pval_adjusted.astype(float) < 0.05).sum()),
            same_drug_regulation=(a.drug_regulation.astype(str) == b.drug_regulation.astype(str)).mean(),
            same_idrem_suggestion=(a.idrem_suggestion.astype(str) == b.idrem_suggestion.astype(str)).mean()))
    tab = pd.DataFrame(rows)
    tab.to_csv(TABLES / "unagi_label_dependence.csv", index=False)
    pd.set_option("display.width", 250)
    print(tab.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
