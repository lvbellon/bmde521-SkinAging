"""Phase 2 C (docs/p2_tc_fresh_cohort_preregistration.md, committed before this ran): download CD4 and CD8 T cells of
the Sound Life cohort (4 Census datasets, healthy, CMV-negative) for the transfer-clock power test.

Run with the Census environment: ~/.venvs/census/bin/python scripts/soundlife_download.py
| Step | How (same rules as scripts/blood_download.py unless stated) |
|---|---|
| Datasets | Census 2025-11-08, the 4 Sound Life datasets below; disease == normal, is_primary_data |
| Visit | per donor, the EARLIEST visit = lowest age among the donor's development stages (pre-registered) |
| Cell types | CD4: name contains "CD4" and "T cell"; CD8: "CD8" and "T cell" |
| Cells | per person at most 100 random cells of that visit (seed 0); people with < 20 cells dropped |
| Age | years from development_stage; young 18-39, middle 40-59, old 60+ |
Output: ~/bmde521_data/blood/soundlife_{cd4,cd8}.h5ad (raw counts, all genes), soundlife_people.csv
"""
import sys
from pathlib import Path

import cellxgene_census
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blood_download import MAX_CELLS, MIN_CELLS, OUT, VERSION, age_years  # noqa: E402

DATASETS = {"47e00f43-6176-44a5-b4d1-f88a1920fcab": "SoundLife_old_M",
            "3cb646ab-d411-4e5b-89eb-082a786c953b": "SoundLife_old_F",
            "420d0f5d-b7ba-4b1e-88d0-44e9f733febd": "SoundLife_young_M",
            "46104f0b-9af5-466a-ae0f-56b8dc1969a2": "SoundLife_young_F"}
CT = {"cd4": "CD4", "cd8": "CD8"}
COLS = ["soma_joinid", "dataset_id", "donor_id", "cell_type", "development_stage", "sex", "assay"]


def main():
    ids = "[" + ", ".join(f"'{d}'" for d in DATASETS) + "]"
    filt = f"dataset_id in {ids} and disease == 'normal' and is_primary_data == True"
    with cellxgene_census.open_soma(census_version=VERSION) as c:
        obs = c["census_data"]["homo_sapiens"].obs.read(value_filter=filt, column_names=COLS).concat().to_pandas()
        for col in COLS[1:]:
            obs[col] = obs[col].astype(str)
        obs["age"] = age_years(obs.development_stage)
        first = obs.groupby("donor_id").age.min()
        obs = obs[obs.age.values == obs.donor_id.map(first).values]          # earliest visit only
        obs["person"] = "SoundLife|" + obs.donor_id
        print("people", obs.person.nunique(), "cells at the earliest visit", len(obs), flush=True)
        people = None
        for ct, key in CT.items():
            o = obs[obs.cell_type.str.contains(key) & obs.cell_type.str.contains("T cell")]
            print(ct, "types:", o.cell_type.value_counts().to_dict(), flush=True)
            rng = np.random.default_rng(0)
            keep = []
            for _, idx in o.groupby("person").indices.items():
                if len(idx) >= MIN_CELLS:
                    keep.append(idx if len(idx) <= MAX_CELLS else rng.choice(idx, MAX_CELLS, replace=False))
            o = o.iloc[np.sort(np.concatenate(keep))]
            a = cellxgene_census.get_anndata(c, organism="Homo sapiens", obs_coords=o.soma_joinid.values,
                                             var_column_names=["feature_id", "feature_name"], obs_column_names=COLS)
            a.obs = a.obs.astype(str)
            a.obs["dataset"] = "SoundLife"
            a.obs["person"] = "SoundLife|" + a.obs.donor_id
            a.obs["age"] = age_years(a.obs.development_stage).values
            a.obs["age_group"] = pd.cut(a.obs.age, [17.9, 39.9, 59.9, 200],
                                        labels=["young", "middle", "old"]).astype(str)
            a.obs["source_dataset"] = a.obs.dataset_id.map(DATASETS)
            a.var_names = a.var.feature_name.astype(str).values
            a.var_names_make_unique()
            a.obs_names = a.obs.soma_joinid.astype(str).values
            p = a.obs.drop_duplicates("person")[["person", "dataset", "donor_id", "sex", "age", "age_group",
                                                 "source_dataset"]]
            print(ct, p.groupby(["sex", "age_group"]).size().unstack(fill_value=0).to_string(), flush=True)
            a.write_h5ad(OUT / f"soundlife_{ct}.h5ad", compression="gzip")
            people = p if people is None else pd.concat([people, p]).drop_duplicates("person")
            print("wrote", ct, a.shape, flush=True)
    people.to_csv(OUT / "soundlife_people.csv", index=False)


if __name__ == "__main__":
    main()
