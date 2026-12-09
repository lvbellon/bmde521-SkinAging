"""Amendment 2: selection rule for the age-reweighted scVI (no age labels used).

Same rule as for every scVI-Age version: iLISI and robust KMeans ARI (mean of 10 k-means seeds) within 0.02 of the base,
means over 3 seeds. Base = plain scVI (scvi_seed0-2), since reweighting changes plain scVI, not scVI-Age.
Cells: Skin Explorer only (no Gur), cell type "Unknown" dropped.
Output: results/tables/age_reweight_rule.csv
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
MARGIN = 0.02
RUNS = [f"scvi_seed{k}" for k in range(3)] + [f"scvi_reweight_s{k}" for k in range(3)] + \
       [f"scvi_resample_s{k}" for k in range(3)]


def main():
    obs_all = ad.read_h5ad(config.GUR_DATA, backed="r").obs.copy()
    keep = (obs_all.dataset.astype(str) != GUR).values
    obs = obs_all[keep]
    load = lambda m: pd.DataFrame(np.load(config.GUR_EMB / f"{m}.npy"),  # noqa: E731
                                  index=np.load(config.GUR_EMB / f"{m}.obs_names.npy")).reindex(obs_all.index).values[keep]
    embs = {m: load(m) for m in ["unintegrated_pca_d10"] + RUNS}
    scib = metrics.scib_table(obs, embs, unintegrated="unintegrated_pca_d10")[["iLISI", "KMeans ARI"]]
    lab_keep = ~obs.cell_type.astype(str).isin(metrics.DROP_LABELS).values
    labels = obs.cell_type.astype(str).values[lab_keep]
    k = len(np.unique(labels))
    ari = {m: np.mean([adjusted_rand_score(labels, KMeans(n_clusters=k, n_init=1, random_state=s)
                                           .fit_predict(embs[m][lab_keep])) for s in range(10)]) for m in RUNS}
    tab = scib.loc[RUNS].assign(kmeans_ari_robust=pd.Series(ari))
    tab["setting"] = [re.sub(r"_(s|seed)\d+$", "", m) for m in tab.index]
    mean = tab.groupby("setting")[["iLISI", "kmeans_ari_robust"]].mean()
    base = mean.loc["scvi"]
    mean["passes_rule"] = (mean.iLISI >= base.iLISI - MARGIN) & (mean.kmeans_ari_robust >= base.kmeans_ari_robust - MARGIN)
    tab.to_csv(config.TABLE_DIR / "age_reweight_rule_runs.csv")
    mean.to_csv(config.TABLE_DIR / "age_reweight_rule.csv")
    print(tab.round(3).to_string(), "\n\n", mean.round(3).to_string())


if __name__ == "__main__":
    main()
