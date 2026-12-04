"""Evaluate the scVI-Age runs (scripts/run_scvi_age.py) against base scVI, and pick lambda with the fixed rule.

| Part | Cells | Metric | Circularity |
|---|---|---|---|
| Integration | evaluation subset (no Gur) | scib-metrics: iLISI, KMeans ARI/NMI, bio conservation, batch correction | no age labels |
| Selection rule (fixed before looking at age) | – | largest lambda_age whose iLISI and KMeans ARI stay within 0.02 of base scVI (same pipeline, lambda = 0) | no age labels |
| Wide-age, TEST donors | 4 wide-age datasets | young/old AUC on the fixed held-out test pair (scheme test_donors) + shuffled control | test donors never in the age loss |
| External | Gur 2022 (91 donors) | scripts/evaluate_gur.py: young/old AUC, continuous-age Spearman + p, Gur mixing, Gur cell type kept | Gur never in the age loss |

Output: results/tables/<out>.csv (default scvi_age_v1)
Usage: python scripts/evaluate_scvi_age.py [--skip-gur] [--prefixes scvi_age_la0_ad0 scvi_age2_] [--out scvi_age_v2]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config, metrics  # noqa: E402

DATA = config.PROCESSED_DIR / "combined_hvg_gur.h5ad"
EMB = config.PROCESSED_DIR / "embeddings_gur"
GUR = "Gur_2022_external"
BASE = "scvi_age_la0_ad0"
MARGIN = 0.02


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-gur", action="store_true")
    ap.add_argument("--prefixes", nargs="*", default=["scvi_age_"], help="which runs to score (file name prefixes)")
    ap.add_argument("--out", default="scvi_age_v1")
    ap.add_argument("--base", default=BASE, help="the lambda = 0 run of the same base model (selection rule)")
    args = ap.parse_args()
    runs = sorted({f.stem for pre in args.prefixes for f in EMB.glob(f"{pre}*.npy")
                   if not f.stem.endswith((".obs_names", "_smoke"))})
    methods = ["unintegrated_pca_d10", "scvi", "sccobra"] + runs
    obs_all = ad.read_h5ad(DATA, backed="r").obs.copy()
    keep = (obs_all.dataset.astype(str) != GUR).values
    obs = obs_all[keep]
    embs = {m: pd.DataFrame(np.load(EMB / f"{m}.npy"), index=np.load(EMB / f"{m}.obs_names.npy"))
            .reindex(obs_all.index).values for m in methods}

    # 1. integration (no Gur)
    scib = metrics.scib_table(obs, {m: z[keep] for m, z in embs.items()}, unintegrated="unintegrated_pca_d10")
    cols = ["iLISI", "KMeans ARI", "KMeans NMI", "Bio conservation", "Batch correction"]
    scib = scib[cols]
    print("scib done\n", scib.round(3).to_string(), flush=True)

    # 2. wide-age datasets, test donors only
    wide = json.loads((config.PROCESSED_DIR / "donor_splits.json").read_text())["leave_one_dataset_out"]
    groups = metrics.eligible_groups(obs, wide)
    age = {}
    for m, z in embs.items():
        a = metrics.summarize_age(metrics.age_signal(obs, z[keep], groups, scheme="test_donors"))["mean"]
        s = metrics.summarize_age(metrics.age_signal(obs, z[keep], groups, scheme="test_donors", shuffle=True,
                                                     n_shuffles=20))["mean"]
        age[m] = dict(wide_test_auc=a, wide_test_auc_shuffled=s)
    age = pd.DataFrame(age).T
    print("wide-age test donors\n", age.round(3).to_string(), flush=True)

    # 3. external Gur
    if not args.skip_gur:
        subprocess.run([sys.executable, "-W", "ignore", str(Path(__file__).with_name("evaluate_gur.py")), "--methods",
                        *methods, "--out", f"{args.out}_gur.csv", "--no-reference"], check=True)
    gur = pd.read_csv(config.TABLE_DIR / f"{args.out}_gur.csv").set_index("method")
    gur = gur[["cell_auc", "donor_auc", "spearman", "spearman_p", "gur_mixing", "gur_celltype_kept"]].add_prefix("gur_")

    tab = scib.join(age).join(gur)
    info = {m: json.loads((EMB / f"{m}.json").read_text()) for m in runs}
    tab["lambda_age"] = [info.get(m, {}).get("lambda_age", np.nan) for m in tab.index]
    tab["lambda_adv"] = [info.get(m, {}).get("lambda_adv", 0.0 if m in info else np.nan) for m in tab.index]
    tab["shuffled"] = [info.get(m, {}).get("shuffle", False) for m in tab.index]
    b = tab.loc[args.base]
    tab["passes_rule"] = ((tab["iLISI"] >= b["iLISI"] - MARGIN) & (tab["KMeans ARI"] >= b["KMeans ARI"] - MARGIN))
    tab.to_csv(config.TABLE_DIR / f"{args.out}.csv")
    cand = tab[tab.passes_rule & ~tab.shuffled.astype(bool) & (tab.lambda_age > 0)]
    pd.set_option("display.width", 250)
    print("\n", tab.round(3).to_string())
    if len(cand):
        best = cand.sort_values(["lambda_age", "lambda_adv"]).index[-1]
        print(f"\nSelection rule (largest lambda_age within {MARGIN} of base iLISI and KMeans ARI): {best}")
    else:
        print("\nSelection rule: no run with lambda_age > 0 passes")


if __name__ == "__main__":
    main()
