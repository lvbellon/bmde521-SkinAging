"""Phase 2 Q3 (docs/p2_tc_celltypes_preregistration.md): same as blood_download.py, for --celltype cd4 | mono.
Original: Amendment 14 (pre-registered 2026-12-09): download CD8 T cells of healthy blood donors from CELLxGENE Census.

Run with the Census environment: ~/.venvs/census/bin/python scripts/blood_download.py [--smoke]
| Step | How |
|---|---|
| Datasets | Census 2025-11-08: OneK1K (3faad104...), AIDA Phase 1 (c838aec3...), lupus-study healthy controls (218acb0f...) |
| Filter | disease == normal, is_primary_data, cell type name contains "CD8" and "T cell" |
| Cells | per person (dataset + donor_id) at most 100 random cells (seed 0); people with < 20 such cells dropped |
| Age | years from development_stage ("NN-year-old"); decade stages ("sixth decade") -> midpoint; group young 18-39, middle 40-59, old 60+ |
Output: ~/bmde521_data/blood/blood_cd8.h5ad (raw counts, all genes) and blood_people.csv
"""
import argparse
from pathlib import Path

import cellxgene_census
import numpy as np
import pandas as pd

OUT = Path.home() / "bmde521_data" / "blood"
VERSION = "2025-11-08"
DATASETS = {"3faad104-2ab8-4434-816d-474d8d2641db": "OneK1K",
            "c838aec3-03ef-4398-b882-0e3912abfff0": "AIDA",
            "218acb0f-9f2f-4f76-b90b-15a4b7c7f629": "Lupus_controls"}
MAX_CELLS, MIN_CELLS = 100, 20


def age_years(stage: pd.Series) -> pd.Series:
    yrs = stage.str.extract(r"(\d+)-year")[0].astype(float)
    words = {"second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9}
    dec = stage.str.extract(r"(\w+) decade")[0].map(words)
    return yrs.fillna((dec - 1) * 10 + 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--celltype", choices=["cd4", "mono"], required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ids = "[" + ", ".join(f"'{d}'" for d in DATASETS) + "]"
    filt = f"dataset_id in {ids} and disease == 'normal' and is_primary_data == True"
    with cellxgene_census.open_soma(census_version=VERSION) as c:
        hs = c["census_data"]["homo_sapiens"]
        obs = hs.obs.read(value_filter=filt, column_names=["soma_joinid", "dataset_id", "donor_id", "cell_type",
                                                             "development_stage", "sex", "assay"]).concat().to_pandas()
        for col in ["dataset_id", "donor_id", "cell_type", "development_stage", "sex", "assay"]:
            obs[col] = obs[col].astype(str)
        if args.celltype == "cd4":
            sel = obs.cell_type.str.contains("CD4") & obs.cell_type.str.contains("T cell")
        else:
            sel = obs.cell_type.str.contains("monocyte")
        print(args.celltype, "types:", obs.cell_type[sel].value_counts().to_dict(), flush=True)
        o = obs[sel].copy()
        o["dataset"] = o.dataset_id.map(DATASETS)
        o["person"] = o.dataset + "|" + o.donor_id
        rng = np.random.default_rng(0)
        keep = []
        for _, idx in o.groupby("person").indices.items():
            if len(idx) >= MIN_CELLS:
                keep.append(idx if len(idx) <= MAX_CELLS else rng.choice(idx, MAX_CELLS, replace=False))
        o = o.iloc[np.sort(np.concatenate(keep))]
        if args.smoke:
            o = o[o.person.isin(o.person.drop_duplicates().sample(30, random_state=0))]
        print("people", o.person.nunique(), "cells", len(o), flush=True)
        a = cellxgene_census.get_anndata(c, organism="Homo sapiens", obs_coords=o.soma_joinid.values,
                                         var_column_names=["feature_id", "feature_name"],
                                         obs_column_names=["soma_joinid", "dataset_id", "donor_id", "cell_type",
                                                           "development_stage", "sex", "assay"])
    a.obs = a.obs.astype(str)
    a.obs["dataset"] = a.obs.dataset_id.map(DATASETS)
    a.obs["person"] = a.obs.dataset + "|" + a.obs.donor_id
    a.obs["age"] = age_years(a.obs.development_stage).values
    a.obs["age_group"] = pd.cut(a.obs.age, [17.9, 39.9, 59.9, 200], labels=["young", "middle", "old"]).astype(str)
    a.var_names = a.var.feature_name.astype(str).values
    a.var_names_make_unique()
    a.obs_names = a.obs.soma_joinid.astype(str).values
    people = a.obs.drop_duplicates("person")[["person", "dataset", "donor_id", "sex", "age", "age_group"]]
    print(people.groupby(["dataset", "sex", "age_group"]).size().unstack(fill_value=0).to_string(), flush=True)
    suf = "_smoke" if args.smoke else ""
    a.write_h5ad(OUT / f"blood_{args.celltype}{suf}.h5ad", compression="gzip")
    people.to_csv(OUT / f"blood_people_{args.celltype}{suf}.csv", index=False)
    print("wrote", a.shape, flush=True)


if __name__ == "__main__":
    main()
