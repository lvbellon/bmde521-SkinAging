"""Amendment 3 (2026-12-09): do integration methods misplace cells of datasets dominated by one cell type?

Written in the report doc before running. Existing embeddings only (nothing retrained).

| Step | How |
|---|---|
| Score per dataset | for each cell, its 30 nearest neighbours among cells of OTHER datasets; the cell counts as "kept" if most of them have its cell type. Score = share of kept cells. Cell type "Unknown" dropped (as query and as neighbour) |
| Methods | scCobra (3 seeds), scVI (10), Harmony (3), CellANOVA (1), no integration (1); mean over seeds |
| Dataset features | share of the most common cell type ("dominance"); number of cells |
| Test | Spearman of score vs dominance and vs size over the 26 datasets (25 Skin Explorer + Gur), per method |

For Gur this equals the existing "Gur cells kept" measure (all Gur cells are fibroblasts).
Output: results/tables/celltype_kept_by_dataset.csv (+ _summary.csv)
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

from src import config, metrics  # noqa: E402

K = 30
FAMILIES = {
    "No integration (PCA)": r"unintegrated_pca_d10",
    "Harmony": r"harmony_d10_s[0-2]",
    "CellANOVA": r"cellanova_d10",
    "scCobra": r"sccobra_s[0-2]",
    "scVI": r"scvi_seed[0-9]",
}


def kept_by_dataset(z, ds, lab):
    out = {}
    for d in np.unique(ds):
        q, r = ds == d, ds != d
        _, idx = NearestNeighbors(n_neighbors=K).fit(z[r]).kneighbors(z[q])
        nb = lab[r][idx]
        same = (nb == lab[q][:, None]).mean(1) > 0.5
        out[d] = same.mean()
    return out


def main():
    obs = ad.read_h5ad(config.GUR_DATA, backed="r").obs
    ok = ~obs.cell_type.astype(str).isin(metrics.DROP_LABELS).values
    obs = obs[ok]
    ds = np.asarray(obs.dataset.astype(str), dtype=object)
    lab = np.asarray(obs.cell_type.astype(str), dtype=object)
    feat = pd.DataFrame({"cells": pd.Series(ds).value_counts(),
                         "dominance": pd.Series(lab).groupby(ds).agg(lambda s: s.value_counts(normalize=True).iloc[0])})
    names = sorted(f.stem for f in config.GUR_EMB.glob("*.npy") if not f.stem.endswith(".obs_names"))
    rows = []
    for fam, rx in FAMILIES.items():
        for m in [n for n in names if re.fullmatch(rx, n)]:
            z = pd.DataFrame(np.load(config.GUR_EMB / f"{m}.npy"),
                             index=np.load(config.GUR_EMB / f"{m}.obs_names.npy")).reindex(obs.index).values
            for d, s in kept_by_dataset(z, ds, lab).items():
                rows.append(dict(family=fam, method=m, dataset=d, kept=s))
            print(m, "done", flush=True)
    per = pd.DataFrame(rows)
    tab = per.groupby(["family", "dataset"]).kept.mean().unstack(0).join(feat)
    tab.to_csv(config.TABLE_DIR / "celltype_kept_by_dataset.csv")
    summ = []
    for fam in FAMILIES:
        r_dom = spearmanr(tab[fam], tab.dominance)
        r_size = spearmanr(tab[fam], tab.cells)
        summ.append(dict(family=fam, mean_kept=tab[fam].mean(), gur=tab.loc["Gur_2022_external", fam],
                         cheng=tab.loc["Cheng_Cho_CellReports_2018", fam],
                         takahashi=tab.loc["Takahashi_Lowry_JournalofInvestigativeDermatology_2020", fam],
                         rho_dominance=r_dom.statistic, p_dominance=r_dom.pvalue,
                         rho_size=r_size.statistic, p_size=r_size.pvalue))
    summ = pd.DataFrame(summ)
    summ.to_csv(config.TABLE_DIR / "celltype_kept_by_dataset_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(tab.sort_values("dominance", ascending=False).round(2).to_string())
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
