"""Robust cell-type quality for the scVI-Age runs (correction C, decided 2026-12-01 AFTER seeing the v2 results;
reported as such).

Why: scib's KMeans ARI comes from ONE k-means run; across the 3 seeds of the shuffled control it ranged 0.40-0.52, so
its noise is larger than the 0.02 margin of the selection rule.

| Metric | How |
|---|---|
| KMeans ARI / NMI, robust | same metric as scib (k = number of cell types), averaged over 10 k-means seeds |
| Per-cell-type kNN purity | for each cell type: mean share of a cell's 30 nearest neighbours with the same label; mean over cell types (each type counts equally, so rare types matter) |

Selection rule (unchanged): largest lambda_age whose iLISI and (robust) KMeans ARI stay within 0.02 of base (means over
3 seeds). Cells: evaluation subset without Gur, cell type "Unknown" dropped.
Output: results/tables/scvi_age_v2_celltype_robust.csv
Usage: python scripts/robust_celltype_metrics.py [--table scvi_age_v2] [--prefix scvi_age] [--base scvi_age_la0_ad0]
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

from src import config, metrics  # noqa: E402

DATA = config.PROCESSED_DIR / "combined_hvg_gur.h5ad"
EMB = config.PROCESSED_DIR / "embeddings_gur"
GUR = "Gur_2022_external"
MARGIN = 0.02


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="scvi_age_v2")
    ap.add_argument("--n-kmeans", type=int, default=10)
    ap.add_argument("--prefix", default="scvi_age")
    ap.add_argument("--base", default="scvi_age_la0_ad0")
    args = ap.parse_args()
    tab = pd.read_csv(config.TABLE_DIR / f"{args.table}.csv", index_col=0)
    runs = [m for m in tab.index if m.startswith(args.prefix)]
    obs = ad.read_h5ad(DATA, backed="r").obs
    keep = ((obs.dataset.astype(str) != GUR) & ~obs.cell_type.astype(str).isin(metrics.DROP_LABELS)).values
    labels = np.asarray(obs.cell_type.astype(str), dtype=str)[keep]
    k = len(np.unique(labels))
    rows = []
    for m in runs:
        z = pd.DataFrame(np.load(EMB / f"{m}.npy"), index=np.load(EMB / f"{m}.obs_names.npy")).reindex(obs.index).values[keep]
        ari, nmi = [], []
        for s in range(args.n_kmeans):
            cl = KMeans(n_clusters=k, n_init=1, random_state=s).fit_predict(z)
            ari.append(adjusted_rand_score(labels, cl))
            nmi.append(normalized_mutual_info_score(labels, cl))
        _, idx = NearestNeighbors(n_neighbors=31).fit(z).kneighbors(z)
        same = (labels[idx[:, 1:]] == labels[:, None]).mean(axis=1)
        purity = pd.Series(same).groupby(labels).mean()
        rows.append(dict(run=m, kmeans_ari_robust=np.mean(ari), kmeans_ari_robust_sd=np.std(ari),
                         kmeans_nmi_robust=np.mean(nmi), celltype_knn_purity=purity.mean(),
                         celltype_knn_purity_min=purity.min(), worst_celltype=purity.idxmin()))
        print(m, {k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in rows[-1].items() if k_ != "run"}, flush=True)
    res = pd.DataFrame(rows).set_index("run").join(tab[["iLISI", "KMeans ARI"]])
    res.to_csv(config.TABLE_DIR / f"{args.table}_celltype_robust.csv")
    res["setting"] = [re.sub(r"_s\d+$", "", i) for i in res.index]
    g = res.groupby("setting")[["iLISI", "KMeans ARI", "kmeans_ari_robust", "kmeans_nmi_robust", "celltype_knn_purity",
                                "celltype_knn_purity_min"]]
    summ = pd.concat({"mean": g.mean(), "sd": g.std()}, axis=1).swaplevel(axis=1).sort_index(axis=1)
    pd.set_option("display.width", 250)
    print("\n", summ.round(3).to_string())
    mean = g.mean()
    base = mean.loc[args.base]
    ok = ((mean.iLISI >= base.iLISI - MARGIN) & (mean.kmeans_ari_robust >= base.kmeans_ari_robust - MARGIN))
    lam = {s: float(re.search(r"_la([0-9.]+)", s).group(1)) for s in mean.index}
    cand = [s for s in mean.index if ok[s] and lam[s] > 0 and "shuffled" not in s]
    print("\nRule with robust KMeans ARI: passes =", {s: bool(ok[s]) for s in mean.index})
    print("Selected:", max(cand, key=lambda s: lam[s]) if cand else "none")


if __name__ == "__main__":
    main()
