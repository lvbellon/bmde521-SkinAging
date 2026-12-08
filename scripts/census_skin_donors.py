"""Feasibility check (2026-12-08, stage-2 idea): does the CELLxGENE Census hold healthy skin donors with known age that
we have not used (not Skin Explorer, not Gur), enough for a bigger young-vs-old test (>= 15 old)?

Metadata only (no expression). Healthy (disease == normal), primary data, tissue_general == "skin of body".
Age parsed from development_stage ("65-year-old human stage" -> 65; decade stages -> midpoint; others -> NaN).
Run in the separate census environment: ~/.venvs/census/bin/python scripts/census_skin_donors.py
Output: results/tables/census_skin_donors.csv (one row per donor), census_skin_datasets.csv (one row per dataset)
"""
import re
from pathlib import Path

import cellxgene_census
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results" / "tables"
COLS = ["dataset_id", "donor_id", "development_stage", "sex", "tissue", "assay", "cell_type", "suspension_type"]
DECADE = {"third": 25, "fourth": 35, "fifth": 45, "sixth": 55, "seventh": 65, "eighth": 75, "ninth": 85}


def age_of(stage):
    s = str(stage)
    m = re.match(r"(\d+)-year-old", s)
    if m:
        return float(m.group(1))
    m = re.match(r"(\w+) decade", s)
    if m and m.group(1) in DECADE:
        return float(DECADE[m.group(1)])
    if "80 year-old and over" in s:
        return 85.0
    return float("nan")


def main():
    with cellxgene_census.open_soma(census_version="2025-11-08") as census:
        obs = cellxgene_census.get_obs(census, "homo_sapiens", column_names=COLS,
                                       value_filter="tissue_general == 'skin of body' and disease == 'normal' "
                                                    "and is_primary_data == True")
        info = census["census_info"]["datasets"].read().concat().to_pandas()
    info = info[["dataset_id", "collection_name", "dataset_title", "collection_doi"]]
    obs["age"] = obs.development_stage.map(age_of)
    obs["fibroblast"] = obs.cell_type.astype(str).str.contains("fibroblast", case=False)
    don = (obs.groupby(["dataset_id", "donor_id"], observed=True)
           .agg(age=("age", "first"), stage=("development_stage", "first"), sex=("sex", "first"),
                tissue=("tissue", lambda x: ";".join(sorted(set(map(str, x))))),
                assay=("assay", "first"), cells=("age", "size"), fibroblasts=("fibroblast", "sum"))
           .reset_index().merge(info, on="dataset_id", how="left"))
    don.to_csv(OUT / "census_skin_donors.csv", index=False)
    ds = (don.assign(young=(don.age >= 18) & (don.age < 40), old=don.age >= 60,
                     fib_ok=don.fibroblasts >= 20)
          .groupby(["dataset_id", "collection_name", "dataset_title", "collection_doi"], dropna=False)
          .agg(donors=("donor_id", "size"), with_age=("age", lambda x: x.notna().sum()), young=("young", "sum"),
               old=("old", "sum"), old_with_20_fibroblasts=("old", lambda x: 0), cells=("cells", "sum"),
               fibroblasts=("fibroblasts", "sum")).reset_index())
    ok = don[(don.age >= 60) & (don.fibroblasts >= 20)].groupby("dataset_id").size()
    ds["old_with_20_fibroblasts"] = ds.dataset_id.map(ok).fillna(0).astype(int)
    ds = ds.sort_values("old", ascending=False)
    ds.to_csv(OUT / "census_skin_datasets.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print(f"{len(don)} healthy skin donors in {don.dataset_id.nunique()} datasets; "
          f"with age {don.age.notna().sum()}; young {((don.age >= 18) & (don.age < 40)).sum()}; old {(don.age >= 60).sum()}")
    print(ds.drop(columns=["dataset_id"]).to_string(index=False))


if __name__ == "__main__":
    main()
