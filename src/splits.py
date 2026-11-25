"""Fixed donor splits (code_agent_handoff.md, section 6c).

Rules
-----
* Splits are by DONOR, never by cell. Donor key = "<dataset>|<donor_id>", because
  donor IDs can repeat across datasets.
* Inside every dataset, donors are split train / validation / test, stratified by
  age group where possible, so wide-age datasets have young and old donors in each split.
* The age head of scVI-Age / scCobra-Age only sees ages of TRAIN donors.
  Lambda tuning uses VALIDATION donors. All reported age metrics use TEST donors.
* The same split file is used for every method (fair comparison).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def age_group(age: float) -> str:
    """'young' (< 40), 'old' (>= 60), 'middle' (40-59, masked), 'unknown'."""
    if age is None or not np.isfinite(age):
        return "unknown"
    if age < config.YOUNG_MAX:
        return "young"
    if age >= config.OLD_MIN:
        return "old"
    return "middle"


def donor_key(dataset: pd.Series, donor_id: pd.Series) -> pd.Series:
    return dataset.astype(str) + "|" + donor_id.astype(str)


def make_donor_splits(
    donors: pd.DataFrame,
    frac_val: float = 0.2,
    frac_test: float = 0.2,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Assign each donor to 'train', 'val' or 'test'.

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
    return out


def wide_age_datasets(donors: pd.DataFrame, min_per_group: int = 2) -> list[str]:
    """Datasets with at least `min_per_group` young AND old donors."""
    counts = donors.pivot_table(index="dataset", columns="age_group",
                                values="donor_key", aggfunc="nunique", fill_value=0)
    for g in ("young", "old"):
        if g not in counts:
            counts[g] = 0
    keep = (counts["young"] >= min_per_group) & (counts["old"] >= min_per_group)
    return sorted(counts.index[keep])


def save_splits(splits: pd.DataFrame, held_out_datasets: list[str], path: Path | None = None):
    path = path or (config.PROCESSED_DIR / "donor_splits.csv")
    splits.to_csv(path, index=False)
    meta = {"seed": config.SEED, "young_max": config.YOUNG_MAX, "old_min": config.OLD_MIN,
            "leave_one_dataset_out": held_out_datasets}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return path


def load_splits(path: Path | None = None) -> pd.DataFrame:
    path = path or (config.PROCESSED_DIR / "donor_splits.csv")
    return pd.read_csv(path)
