"""Phase 2 C, step 0 (metadata only, no expression read; 2026-12-22): is there a blood cohort in CELLxGENE Census with
young and old healthy adults that the transfer clock has never seen (not OneK1K, AIDA or the lupus-study controls)?

Run with the Census environment: ~/.venvs/census/bin/python scripts/p2_blood_cohort_search.py
| Step | How |
|---|---|
| Cells | Census 2025-11-08, homo_sapiens, tissue_general == blood, disease == normal, is_primary_data |
| Person | dataset_id + donor_id |
| Age | as scripts/blood_download.age_years (years, or decade midpoints); young 18-39, middle 40-59, old 60+ |
| Cell types | per dataset: people with >= 20 CD4 T cells, CD8 T cells, monocytes (name match as blood_download.py) |
Output: results/tables/p2_blood_cohort_search.csv (one row per dataset), sorted by old people with >= 20 CD4 T cells.
"""
import sys
from pathlib import Path

import cellxgene_census
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blood_download import DATASETS, VERSION, age_years  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "tables" / "p2_blood_cohort_search.csv"
CT = {"cd4": lambda s: s.str.contains("CD4") & s.str.contains("T cell"),
      "cd8": lambda s: s.str.contains("CD8") & s.str.contains("T cell"),
      "mono": lambda s: s.str.contains("monocyte")}


def main():
    filt = "tissue_general == 'blood' and disease == 'normal' and is_primary_data == True"
    cols = ["dataset_id", "donor_id", "cell_type", "development_stage", "sex", "assay"]
    with cellxgene_census.open_soma(census_version=VERSION) as c:
        obs = c["census_data"]["homo_sapiens"].obs.read(value_filter=filt, column_names=cols).concat().to_pandas()
        ds = c["census_info"]["datasets"].read().concat().to_pandas()
    print("cells", len(obs), flush=True)
    for col in cols:
        obs[col] = obs[col].astype(str)
    obs["person"] = obs.dataset_id + "|" + obs.donor_id
    for k, f in CT.items():
        obs[k] = f(obs.cell_type)
    per = obs.groupby("person").agg(dataset_id=("dataset_id", "first"), stage=("development_stage", "first"),
                                    sex=("sex", "first"), assay=("assay", "first"), cells=("cell_type", "size"),
                                    **{k: (k, "sum") for k in CT})
    per["age"] = age_years(per.stage)
    per["group"] = pd.cut(per.age, [17.5, 39.5, 59.5, 200], labels=["young", "middle", "old"])
    rows = []
    for d, q in per.groupby("dataset_id"):
        r = dict(dataset_id=d, seen=DATASETS.get(d, ""), people=len(q), with_age=int(q.age.notna().sum()),
                 assay=q.assay.mode().iat[0])
        for g in ("young", "old"):
            for sx in ("female", "male"):
                r[f"{g}_{sx[0].upper()}"] = int(((q.group == g) & (q.sex == sx)).sum())
            for k in CT:
                r[f"{g}_{k}20"] = int(((q.group == g) & (q[k] >= 20)).sum())
        rows.append(r)
    t = pd.DataFrame(rows).merge(ds[["dataset_id", "collection_name", "dataset_title"]], on="dataset_id", how="left")
    t = t.sort_values(["old_cd420", "old_F"], ascending=False)
    t.to_csv(OUT, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 45)
    print(t[t.old_F + t.old_M > 0].drop(columns=["dataset_id"]).head(30).to_string(index=False))


if __name__ == "__main__":
    main()
