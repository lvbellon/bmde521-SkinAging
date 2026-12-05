"""Gur age results: SAMPLE level (old, 91 "donors") vs PERSON level (fixed, 53 people; src/gur.py). 2026-12-05.
Old values are read from git (commit 1418989 = main before the fix); new values from results/tables/.
Usage: python scripts/gur_person_compare.py [--ref 1418989]

| Output (results/tables/) | Content |
|---|---|
| gur_person_vs_sample.csv | per table, method (and probe): each Gur age metric at sample level, at person level, and the change |
"""
import argparse
import io
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

TABLES = {   # table -> (key columns, metrics)
    "gur_external": (["method"], ["cell_auc", "donor_auc", "cell_auc_shuffled", "spearman", "spearman_p",
                                  "calibrated_score"]),
    "scvi_age_v1_gur": (["method"], ["cell_auc", "donor_auc", "cell_auc_shuffled", "spearman", "spearman_p"]),
    "scvi_age_v2_gur": (["method"], ["cell_auc", "donor_auc", "cell_auc_shuffled", "spearman", "spearman_p"]),
    "sccobra_age_v1_gur": (["method"], ["cell_auc", "donor_auc", "cell_auc_shuffled", "spearman", "spearman_p"]),
    "sccobra_age_v2_gur": (["method"], ["cell_auc", "donor_auc", "cell_auc_shuffled", "spearman", "spearman_p"]),
    "sccobra_age_v3_gur": (["method"], ["cell_auc", "donor_auc", "cell_auc_shuffled", "spearman", "spearman_p"]),
    "nonlinear_probe": (["method", "probe"], ["gur_cell_auc", "gur_donor_auc", "gur_cell_auc_shuffled",
                                              "gur_spearman_cv", "gur_spearman_p"]),
    "external_gur_transfer_summary": (["datasets"], None),
}


def old_table(ref, name):
    root = Path(__file__).resolve().parents[1]
    txt = subprocess.run(["git", "show", f"{ref}:results/tables/{name}.csv"], cwd=root, capture_output=True,
                         text=True, check=True).stdout
    return pd.read_csv(io.StringIO(txt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="1418989")   # last commit before the person-level fix
    args = ap.parse_args()
    rows = []
    for name, (keys, cols) in TABLES.items():
        new_f = config.TABLE_DIR / f"{name}.csv"
        if not new_f.exists():
            print("missing (not re-run yet):", name)
            continue
        old, new = old_table(args.ref, name), pd.read_csv(new_f)
        cols = cols or [c for c in new.columns if c not in keys and pd.api.types.is_numeric_dtype(new[c])]
        cols = [c for c in cols if c in old.columns and c in new.columns]
        m = old.merge(new, on=keys, suffixes=("_sample", "_person"))
        for _, r in m.iterrows():
            for c in cols:
                rows.append(dict(table=name, **{k: r[k] for k in keys}, metric=c,
                                 sample_level=r[f"{c}_sample"], person_level=r[f"{c}_person"],
                                 change=r[f"{c}_person"] - r[f"{c}_sample"]))
    t = pd.DataFrame(rows)
    t.to_csv(config.TABLE_DIR / "gur_person_vs_sample.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
