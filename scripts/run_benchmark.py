"""Benchmark every saved embedding on the evaluation subset (src/metrics.py).

Usage: python scripts/run_benchmark.py [--methods m1 m2 ...] [--skip-scib] [--n-shuffles 20]
Outputs (results/tables/):
  benchmark_scib.csv          batch mixing + cell-type quality (scib-metrics, raw values)
  benchmark_age_groups.csv    age AUC per method x scheme x control x dataset x cell type
  benchmark_age_summary.csv   mean AUC per dataset and overall, + calibrated age-signal score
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

from src import baselines, config, metrics  # noqa: E402

# Main comparison: every method at 10 dimensions (scCobra's latent size is fixed at 10).
# The 50-dimension versions of PCA / Harmony / CellANOVA are kept as a sensitivity check.
DEFAULT_METHODS = ["unintegrated_pca_d10", "harmony_d10", "scvi", "sccobra", "cellanova_d10",
                   "unintegrated_pca", "harmony", "cellanova"]
UNINTEGRATED = "unintegrated_pca_d10"
SCHEMES = ["all_donors", "test_donors"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="*", default=DEFAULT_METHODS)
    p.add_argument("--skip-scib", action="store_true")
    p.add_argument("--n-shuffles", type=int, default=20)
    args = p.parse_args()

    adata = ad.read_h5ad(config.PROCESSED_DIR / "combined_hvg.h5ad")
    ev = np.load(baselines.EMB_DIR / "eval_subset.obs_names.npy", allow_pickle=False)
    adata = adata[ev].copy()
    obs = adata.obs
    wide = json.loads((config.PROCESSED_DIR / "donor_splits.json").read_text())["leave_one_dataset_out"]

    emb = {}
    for m in args.methods:
        z, names = baselines.load_embedding(m)
        emb[m] = pd.DataFrame(z, index=names).reindex(obs.index).values
        assert not np.isnan(emb[m]).any(), f"{m}: missing cells of the evaluation subset"
    log(len(obs), "cells;", "methods:", list(emb))

    # 1. batch mixing + cell-type quality
    if not args.skip_scib:
        log("scib-metrics ...")
        scib = metrics.scib_table(obs, emb, unintegrated=UNINTEGRATED)
        scib.to_csv(config.TABLE_DIR / "benchmark_scib.csv")
        log("scib done\n", scib.round(3).to_string())

    # 2. age signal: methods + reference (each wide-age dataset alone)
    groups = metrics.eligible_groups(obs, wide)
    groups.to_csv(config.TABLE_DIR / "benchmark_age_eligible_groups.csv", index=False)
    log(f"{len(groups)} (dataset, cell type) groups with >= 2 young and >= 2 old donors")
    dims = sorted({z.shape[1] for z in emb.values()} | {50})
    refs = {d: metrics.reference_embeddings(adata, wide, n_pcs=d) for d in dims}  # same size as each method

    rows = []
    for scheme in SCHEMES:
        for control in ["none", "shuffled"]:
            kw = dict(scheme=scheme, shuffle=control == "shuffled", n_shuffles=args.n_shuffles)
            for m, z in emb.items():
                rows.append(metrics.age_signal(obs, z, groups, **kw).assign(method=m, scheme=scheme, control=control))
            for d, ref in refs.items():
                for ds, (z, names) in ref.items():
                    o = obs.loc[names]
                    g = groups[groups[metrics.BATCH_KEY] == ds]
                    rows.append(metrics.age_signal(o, z, g, **kw).assign(method=f"reference_d{d}", scheme=scheme,
                                                                          control=control))
            log("age signal:", scheme, control)
    age = pd.concat(rows, ignore_index=True)
    age.to_csv(config.TABLE_DIR / "benchmark_age_groups.csv", index=False)

    # 3. summary + calibrated score (per dataset and overall)
    summ = []
    for (m, scheme, control), df in age.groupby(["method", "scheme", "control"]):
        for value in ["cell_auc", "donor_auc"]:
            summ.append(metrics.summarize_age(df, value).rename((m, scheme, control, value)))
    summ = pd.DataFrame(summ)
    summ.index = pd.MultiIndex.from_tuples(summ.index, names=["method", "scheme", "control", "value"])
    out = summ.xs("none", level="control").copy()
    shuf = summ.xs("shuffled", level="control")
    # One fixed ceiling for every method: the wide-age dataset alone, 50 PCs (the most age signal the data
    # itself shows). A 10-PC reference holds almost no age signal (AUC ~ shuffled), so it cannot be the
    # positive control, and a size-matched reference would make the score unstable.
    ref_name = f"reference_d{max(dims)}"
    cal = out.copy()
    for idx in out.index:
        m, scheme, value = idx
        ref_idx = (ref_name, scheme, value)
        cal.loc[idx] = metrics.calibrated_score(out.loc[idx], shuf.loc[idx], out.loc[ref_idx])
    table = pd.concat({"auc": out, "auc_shuffled": shuf, "calibrated_score": cal}, names=["quantity"])
    table.to_csv(config.TABLE_DIR / "benchmark_age_summary.csv")
    log("done\n", table.xs("cell_auc", level="value").round(3).to_string())


if __name__ == "__main__":
    main()
