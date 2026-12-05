"""Gur 2022: SAMPLES vs PEOPLE (found 2026-12-05).

In the Steele et al. fibroblast atlas, Gur's `donor_id` (Gur-22-AB10128, ...) is a SAMPLE id; the person is the column
`Donor identifier` (Ctrl003, ...). 91 samples come from 53 people (29 people with 1 sample, 24 with 2-7). Each person
has one age and one sex. Per age group: young 30 samples / 23 people, middle 43 / 23, old 18 / 7.

Every Gur analysis must group by PERSON: held-out splits (otherwise other samples of a held-out person stay in
training), donor pseudobulks and age permutations (otherwise a person's samples can get different shuffled ages).

| Function | Use |
|---|---|
| sample_person() | Series: sample donor_id -> person id ("Gur-22-Ctrl003"); cached in <data>/processed/gur_sample_person.csv |
| to_person_level(obs) | copy of obs with donor_id / donor_key of Gur cells replaced by the person (other datasets unchanged); the sample id is kept in `gur_sample` |
"""
import pandas as pd

from . import config

ATLAS = config.DATA_DIR / "external" / "steele" / "human_dermal_fibroblast_atlas.h5ad"
CACHE = config.PROCESSED_DIR / "gur_sample_person.csv"
GUR = "Gur_2022_external"


def sample_person() -> pd.Series:
    if not CACHE.exists():
        import anndata as ad
        o = ad.read_h5ad(ATLAS, backed="r").obs
        o = o[o.Author.astype(str) == "Gur_2022"]
        t = (pd.DataFrame({"sample": o.donor_id.astype(str).values,
                           "person": "Gur-22-" + o["Donor identifier"].astype(str).values})
             .drop_duplicates())
        assert t["sample"].is_unique, "a Gur sample maps to more than one person"
        t.to_csv(CACHE, index=False)
    return pd.read_csv(CACHE).set_index("sample")["person"]


def to_person_level(obs: pd.DataFrame) -> pd.DataFrame:
    obs = obs.copy()
    g = (obs.dataset.astype(str) == GUR).values
    sample = obs.donor_id.astype(str)
    person = sample.map(sample_person())
    already = sample.str.contains("Ctrl")
    assert person[g & ~already.values].notna().all(), "Gur sample without a person"
    new = person.where(g & ~already.values, sample)
    obs["gur_sample"] = sample.where(g, "")
    for col in ("donor_id", "donor_key"):
        obs[col] = obs[col].astype(str)
    obs.loc[g, "donor_id"] = new[g].values
    obs.loc[g, "donor_key"] = (GUR + "|" + new[g]).values
    return obs
