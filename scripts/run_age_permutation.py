"""Is the real-age signal more than chance? Exact permutation test per wide-age dataset + pooled over datasets,
and a sensitivity table for the choice of datasets (src/metrics.py: exact_permutation, pooled_permutation_p).

| Output (results/tables/) | Content |
|---|---|
| benchmark_age_permutation.csv | per method x dataset: observed AUC, exact one-sided p, smallest possible p |
| benchmark_age_permutation_null.csv | every labelling (the null distributions, for figures) |
| benchmark_age_sensitivity.csv | per method x dataset set: mean AUC, shuffled AUC, calibrated score, pooled p |

Dataset sets: all 4 wide-age datasets (main, chosen before any result); without Belote; Boldo + Zou only
(post hoc: chosen after seeing the results, so it is only a sensitivity check).
Scheme: all_donors (every young x old pair held out). Methods: the 10-dimension comparison + reference (50 PCs).
Usage: python scripts/run_age_permutation.py   (needs benchmark_age_summary.csv from scripts/run_benchmark.py)
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import baselines, config, metrics  # noqa: E402

METHODS = ["unintegrated_pca_d10", "harmony_d10", "scvi", "sccobra", "cellanova_d10"]
REFERENCE = "reference_d50"
SCHEME = "all_donors"
T = config.TABLE_DIR


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def dataset_sets(wide):
    short = {d.split("_")[0]: d for d in wide}
    return {"all 4 (main)": list(wide),
            "without Belote": [d for d in wide if d != short["Belote"]],
            "Boldo + Zou only (post hoc)": [short["Boldo"], short["Zou"]]}


def main():
    adata = ad.read_h5ad(config.PROCESSED_DIR / "combined_hvg.h5ad")
    adata = adata[np.load(baselines.EMB_DIR / "eval_subset.obs_names.npy")].copy()
    obs = adata.obs
    wide = json.loads((config.PROCESSED_DIR / "donor_splits.json").read_text())["leave_one_dataset_out"]
    groups = metrics.eligible_groups(obs, wide)

    inputs = {}   # method -> {dataset: (obs, z)}
    for m in METHODS:
        z, names = baselines.load_embedding(m)
        z = pd.DataFrame(z, index=names).reindex(obs.index).values
        inputs[m] = {ds: (obs, z) for ds in wide}
    ref = metrics.reference_embeddings(adata, wide, n_pcs=50)
    inputs[REFERENCE] = {ds: (obs.loc[names], z) for ds, (z, names) in ref.items()}

    nulls, rows = [], []
    for m, per_ds in inputs.items():
        for ds, (o, z) in per_ds.items():
            t = time.time()
            perm = metrics.exact_permutation(o, z, groups, ds, scheme=SCHEME)
            nulls.append(perm.assign(method=m, dataset=ds))
            ob = perm[perm.observed].iloc[0]
            rows.append(dict(method=m, dataset=ds, n_labellings=len(perm),
                             cell_auc=ob.cell_auc, p_cell=(perm.cell_auc >= ob.cell_auc - 1e-12).mean(),
                             donor_auc=ob.donor_auc, p_donor=(perm.donor_auc >= ob.donor_auc - 1e-12).mean(),
                             smallest_possible_p=1 / len(perm)))
            log(m, ds.split("_")[0], f"{len(perm)} labellings, {time.time() - t:.0f}s")
    null = pd.concat(nulls, ignore_index=True)
    null.to_csv(T / "benchmark_age_permutation_null.csv", index=False)
    perm_tab = pd.DataFrame(rows)
    perm_tab.to_csv(T / "benchmark_age_permutation.csv", index=False)

    # sensitivity: mean AUC, shuffled AUC (benchmark, 20 random shuffles), calibrated score, pooled p
    summ = pd.read_csv(T / "benchmark_age_summary.csv")
    summ = summ[(summ.scheme == SCHEME) & (summ.value == "cell_auc")]
    auc = summ[summ.quantity == "auc"].set_index("method")
    shuf = summ[summ.quantity == "auc_shuffled"].set_index("method")
    sens = []
    for name, dss in dataset_sets(wide).items():
        ref_auc, ref_shuf = auc.loc[REFERENCE, dss].mean(), shuf.loc[REFERENCE, dss].mean()
        for m in METHODS + [REFERENCE]:
            a, s = auc.loc[m, dss].mean(), shuf.loc[m, dss].mean()
            nl = {ds: null[(null.method == m) & (null.dataset == ds)].cell_auc.values for ds in dss}
            ob = {ds: perm_tab[(perm_tab.method == m) & (perm_tab.dataset == ds)].cell_auc.iloc[0] for ds in dss}
            sens.append(dict(datasets=name, method=m, auc=a, auc_shuffled=s,
                             calibrated_score=metrics.calibrated_score(a, s, ref_auc) if m != REFERENCE else 1.0,
                             pooled_p=metrics.pooled_permutation_p(nl, ob)))
    sens = pd.DataFrame(sens)
    sens.to_csv(T / "benchmark_age_sensitivity.csv", index=False)
    pd.set_option("display.width", 200)
    log("done\n", perm_tab.assign(dataset=perm_tab.dataset.str.split("_").str[0]).round(3).to_string(index=False))
    print(sens.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
