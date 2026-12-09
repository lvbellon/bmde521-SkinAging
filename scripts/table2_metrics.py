"""Report Table 2: batch mixing (iLISI) and cell-type quality (robust KMeans ARI) for every method, on the SAME cells.

Dr. Ding asked for the trade-off: keep age signal without losing batch mixing and cell types, for every method. These
are evaluation metrics on embeddings that already exist (no new training). Cells: the Skin Explorer cells of the
evaluation file (no Gur), cell type "Unknown" dropped; the same cells for every method, so the numbers are comparable
(benchmark_scib.csv used the full combined set and is not mixed with this table).
Robust ARI = mean of 10 k-means runs (as in the selection rule). Values are means over seeds.
Output: results/tables/table2_integration.csv
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from src import config, metrics  # noqa: E402

GUR = "Gur_2022_external"
FAMILIES = {
    "No integration (PCA)": r"unintegrated_pca_d10",
    "Harmony": r"harmony_d10_s[0-2]",
    "CellANOVA": r"cellanova_d10",
    "scCobra": r"sccobra_s[0-2]",
    "scVI": r"scvi_seed[0-9]",
    "scVI, Gur never seen (projected)": r"scvi_refmap_s[0-2]",
    "scVI-Age v2": r"scvi_age2_la10_ad0(_s[1-9])?",
    "scVI-Age v2, shuffled ages": r"scvi_age2_la10_ad0_shuffled(_s[12])?",
}


def main():
    obs_all = ad.read_h5ad(config.GUR_DATA, backed="r").obs.copy()
    keep = (obs_all.dataset.astype(str) != GUR).values
    obs = obs_all[keep]
    names = sorted(f.stem for f in config.GUR_EMB.glob("*.npy") if not f.stem.endswith(".obs_names"))
    runs = {m: fam for fam, rx in FAMILIES.items() for m in names if re.fullmatch(rx, m)}
    load = lambda m: pd.DataFrame(np.load(config.GUR_EMB / f"{m}.npy"),  # noqa: E731
                                  index=np.load(config.GUR_EMB / f"{m}.obs_names.npy")).reindex(obs_all.index).values[keep]
    embs = {m: load(m) for m in runs}
    if "unintegrated_pca_d10" not in embs:
        embs["unintegrated_pca_d10"] = load("unintegrated_pca_d10")
    scib = metrics.scib_table(obs, embs, unintegrated="unintegrated_pca_d10")[["iLISI", "KMeans ARI"]]
    lab = ~obs.cell_type.astype(str).isin(metrics.DROP_LABELS).values
    labels = obs.cell_type.astype(str).values[lab]
    k = len(np.unique(labels))
    rows = []
    for m, fam in runs.items():
        ari = np.mean([adjusted_rand_score(labels, KMeans(n_clusters=k, n_init=1, random_state=s).fit_predict(embs[m][lab]))
                       for s in range(10)])
        rows.append(dict(method=m, family=fam, iLISI=scib.loc[m, "iLISI"], kmeans_ari_robust=ari))
        print(rows[-1], flush=True)
    per_run = pd.DataFrame(rows)
    per_run.to_csv(config.TABLE_DIR / "table2_integration_runs.csv", index=False)
    tab = per_run.groupby("family", sort=False)[["iLISI", "kmeans_ari_robust"]].agg(["mean", "std", "count"])
    tab.to_csv(config.TABLE_DIR / "table2_integration.csv")
    print(tab.round(3).to_string())


if __name__ == "__main__":
    main()
