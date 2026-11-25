"""Fixed donor splits (code_agent_handoff.md, section 6c).

Rules
-----
* Splits are by DONOR, never by cell. Donor key = "<dataset>|<donor_id>", because
  donor IDs can repeat across datasets.
* Inside every dataset, donors are split train / test, stratified by age group,
  so wide-age datasets have young and old donors in both splits.
* No fixed validation split (decision 2026-11-25): wide-age datasets have only
  2-3 young donors, so a validation split would hold no young donor. Tuning
  (lambda values) uses leave-one-dataset-out over the wide-age datasets, on
  TRAIN donors only. TEST donors are used once, for the final results.
* The age head of scVI-Age / scCobra-Age only sees ages of TRAIN donors with
  `age_label_ok` (young or old, dataset not in config.AGE_LABEL_EXCLUDED_DATASETS).
* The same split file is used for every method (fair comparison).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def age_group(age: float) -> str:
    """'pediatric' (< 18, masked), 'young' (18-39), 'middle' (40-59, masked), 'old' (>= 60), 'unknown'."""
    if age is None or not np.isfinite(age):
        return "unknown"
    if age < config.ADULT_MIN:
        return "pediatric"
    if age < config.YOUNG_MAX:
        return "young"
    if age >= config.OLD_MIN:
        return "old"
    return "middle"


def donor_key(dataset: pd.Series, donor_id: pd.Series) -> pd.Series:
    return dataset.astype(str) + "|" + donor_id.astype(str)


def make_donor_splits(
    donors: pd.DataFrame,
    frac_val: float = 0.0,
    frac_test: float = 0.2,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Assign each donor to 'train' or 'test' ('val' only if frac_val > 0).

    `donors` needs columns: donor_key, dataset, age_group.
    Donors with unknown age are put in 'train' (they never reach the age head
    and are useful for integration). Within each (dataset, age_group) stratum,
    donors are shuffled and the first ones go to test, then val. A stratum with
    1 donor stays in train; with 2 donors, one goes to test.
    """
    rng = np.random.default_rng(seed)
    out = donors.copy()
    out["split"] = "train"
    for (_, grp), idx in out.groupby(["dataset", "age_group"]).groups.items():
        if grp == "unknown":
            continue
        idx = np.array(list(idx))
        rng.shuffle(idx)
        n = len(idx)
        n_test = int(round(n * frac_test)) if n >= 3 else (1 if n == 2 else 0)
        n_val = int(round(n * frac_val)) if n >= 4 else 0
        out.loc[idx[:n_test], "split"] = "test"
        out.loc[idx[n_test:n_test + n_val], "split"] = "val"
    out["age_label_ok"] = age_label_ok(out)
    return out


def age_label_ok(donors: pd.DataFrame) -> pd.Series:
    """True if the donor's age group can be used by the age head / age metrics."""
    return (donors["age_group"].isin(["young", "old"])
            & ~donors["dataset"].isin(config.AGE_LABEL_EXCLUDED_DATASETS))


def age_coverage(donors: pd.DataFrame) -> pd.Series:
    """Per dataset: 'wide' (>= WIDE_AGE_MIN young and old donors with usable age
    labels), 'some' (>= SOME_AGE_MIN of each), or 'none'."""
    d = donors[age_label_ok(donors)]
    counts = (d.groupby(["dataset", "age_group"])["donor_key"].nunique()
                .unstack(fill_value=0)
                .reindex(index=sorted(donors["dataset"].unique()), columns=["young", "old"], fill_value=0))
    lo = counts.min(axis=1)
    return pd.Series(np.where(lo >= config.WIDE_AGE_MIN, "wide",
                              np.where(lo >= config.SOME_AGE_MIN, "some", "none")),
                     index=counts.index, name="age_coverage")


def wide_age_datasets(donors: pd.DataFrame) -> list[str]:
    """Datasets with at least WIDE_AGE_MIN young AND old donors (usable age labels)."""
    cov = age_coverage(donors)
    return sorted(cov.index[cov == "wide"])


def save_splits(splits: pd.DataFrame, held_out_datasets: list[str], path: Path | None = None,
                extra: dict | None = None):
    path = path or (config.PROCESSED_DIR / "donor_splits.csv")
    splits.to_csv(path, index=False)
    meta = {"seed": config.SEED, "adult_min": config.ADULT_MIN, "young_max": config.YOUNG_MAX,
            "old_min": config.OLD_MIN,
            "age_label_excluded_datasets": config.AGE_LABEL_EXCLUDED_DATASETS,
            "tuning": "leave-one-dataset-out over leave_one_dataset_out, train donors only",
            "leave_one_dataset_out": held_out_datasets, **(extra or {})}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return path


def load_splits(path: Path | None = None) -> pd.DataFrame:
    path = path or (config.PROCESSED_DIR / "donor_splits.csv")
    return pd.read_csv(path)
