"""Continuous-age version of the real-age signal (src/metrics.py: age_regression_permutation).

Uses every adult donor with an age (also the 40-59-year-olds left out of the young / old metric): leave-one-donor-out
ridge regression of age on the embedding, Spearman correlation of predicted vs true age over donors, mean over cell
types. Significance: donor ages permuted inside each dataset (n_perm times); pooled p over datasets.
Leave-one-out predictions are biased downward when there is no signal, so compare with the permutation null mean.

| Output (results/tables/) | Content |
|---|---|
| benchmark_age_regression.csv | per method x dataset: Spearman, null mean, p, number of donors |
| benchmark_age_regression_null.csv | permutation nulls |
| benchmark_age_regression_pooled.csv | per method x dataset set: mean Spearman, null mean, pooled p |

Usage: python scripts/run_age_regression.py [--n-perm 1000] [--jobs 6]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from src import baselines, config, metrics  # noqa: E402

METHODS = ["unintegrated_pca_d10", "harmony_d10", "scvi", "sccobra", "cellanova_d10"]
REFERENCE = "reference_d50"
T = config.TABLE_DIR


def run_method(m, per_ds, groups, n_perm):
    out = []
    for ds, (o, z) in per_ds.items():
        t = time.time()
        r = metrics.age_regression_permutation(o, z, groups, ds, n_perm=n_perm)
        out.append(r.assign(method=m, dataset=ds))
        print(time.strftime("%H:%M:%S"), m, ds.split("_")[0], f"{time.time() - t:.0f}s", flush=True)
    return pd.concat(out, ignore_index=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    adata = ad.read_h5ad(config.PROCESSED_DIR / "combined_hvg.h5ad")
    adata = adata[np.load(baselines.EMB_DIR / "eval_subset.obs_names.npy")].copy()
    obs = adata.obs
    wide = json.loads((config.PROCESSED_DIR / "donor_splits.json").read_text())["leave_one_dataset_out"]
    groups = metrics.eligible_groups(obs, wide)   # same (dataset, cell type) groups as the young / old metric

    inputs = {}
    for m in METHODS:
        z, names = baselines.load_embedding(m)
        z = pd.DataFrame(z, index=names).reindex(obs.index).values
        inputs[m] = {ds: (obs, z) for ds in wide}
    ref = metrics.reference_embeddings(adata, wide, n_pcs=50)
    inputs[REFERENCE] = {ds: (obs.loc[names], z) for ds, (z, names) in ref.items()}

    res = Parallel(n_jobs=args.jobs)(delayed(run_method)(m, per_ds, groups, args.n_perm) for m, per_ds in inputs.items())
    null = pd.concat(res, ignore_index=True)
    null.to_csv(T / "benchmark_age_regression_null.csv", index=False)

    rows = []
    for (m, ds), g in null.groupby(["method", "dataset"], sort=False):
        ob = g[g.observed].spearman.iloc[0]
        nl = g[~g.observed].spearman.values
        rows.append(dict(method=m, dataset=ds, n_donors=int(g.n_donors_max.iloc[0]), spearman=ob,
                         null_mean=nl.mean(), p=((nl >= ob - 1e-12).sum() + 1) / (len(nl) + 1)))
    tab = pd.DataFrame(rows)
    tab.to_csv(T / "benchmark_age_regression.csv", index=False)

    short = {d.split("_")[0]: d for d in wide}
    sets = {"all 4 (main)": list(wide), "without Belote": [d for d in wide if d != short["Belote"]],
            "Boldo + Zou only (post hoc)": [short["Boldo"], short["Zou"]]}
    pooled = []
    for name, dss in sets.items():
        for m in METHODS + [REFERENCE]:
            sub = null[(null.method == m) & null.dataset.isin(dss)]
            nls = {ds: sub[(sub.dataset == ds) & ~sub.observed].spearman.values for ds in dss}
            obs_ = {ds: sub[(sub.dataset == ds) & sub.observed].spearman.iloc[0] for ds in dss}
            pooled.append(dict(datasets=name, method=m, spearman=np.mean(list(obs_.values())),
                               null_mean=np.mean([v.mean() for v in nls.values()]),
                               pooled_p=metrics.pooled_permutation_p(nls, obs_)))
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(T / "benchmark_age_regression_pooled.csv", index=False)
    pd.set_option("display.width", 200)
    print(tab.assign(dataset=tab.dataset.str.split("_").str[0]).round(3).to_string(index=False))
    print(pooled.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
