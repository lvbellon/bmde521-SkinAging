"""Metadata audit over all Skin Explorer h5ad files (step 0).

Produces one donor table (one row per donor) and one dataset table
(one row per dataset). Reads only `obs` (and a few matrix rows for the
raw-count check), so it runs on a laptop.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, io_utils
from .splits import age_coverage, age_group, donor_key

# Column names in the Skin Explorer h5ad files (verified on all 25 files,
# 2026-11-25). The first candidate found in obs is used; the HCA-style names
# are kept as fallbacks.
COLUMNS = {
    "study_id": ["Study ID", "study_id"],
    "donor_id": ["Donor ID", "donor_id", "individual_id", "donor"],
    "sample_id": ["Sample ID", "sample_id"],
    "age_years": ["Age (years)", "age_years", "age"],
    "age_range": ["Age (range)", "age_range"],
    "sex": ["Sex", "sex_ontology_term", "sex"],
    "region_1": ["Anatomical region level 1", "anatomical_region_level_1"],
    "region_2": ["Anatomical region level 2", "anatomical_region_level_2"],
    "region_3": ["Anatomical region level 3", "anatomical_region_level_3"],
    "technology": ["Assay (ontology term)", "library_preparation_protocol_ontology_term", "assay"],
    "suspension": ["suspension_type"],  # not in Skin Explorer obs
    "disease": ["Disease", "disease", "disease_ontology_term"],
    "site_condition": ["Sampled site condition"],  # healthy vs adjacent (to a lesion)
    "sample_source": ["Sample source"],
    "cell_type": ["Cell type", "integrated_annotation_L1", "individual_annotation_L1", "cell_type"],
}

FIBROBLAST_PATTERN = re.compile(r"fibro", re.IGNORECASE)


def resolve_columns(obs: pd.DataFrame) -> dict[str, str | None]:
    return {k: next((c for c in cands if c in obs.columns), None) for k, cands in COLUMNS.items()}


def parse_age(value) -> float:
    """Age in years from a value such as 34, '34', '34.0', 'unknown' -> float or nan."""
    try:
        v = float(str(value).strip())
        return v if np.isfinite(v) and 0 <= v < 120 else np.nan
    except ValueError:
        return np.nan


def parse_age_range(value) -> tuple[float, float]:
    """'40-49' / '40_49' / '60+' -> (low, high); anything else -> (nan, nan)."""
    s = str(value)
    m = re.match(r"^\s*(\d+)\s*[-_–to]+\s*(\d+)\s*$", s)
    if m:
        return float(m.group(1)), float(m.group(2))
    m = re.match(r"^\s*(\d+)\s*\+\s*$", s)
    if m:
        return float(m.group(1)), np.nan
    return np.nan, np.nan


def short_name(dataset: str) -> str:
    """'Tabib_Lafyatis_NatureCommunications_2021' -> 'Tabib 2021' (for figures)."""
    parts = str(dataset).split("_")
    return f"{parts[0]} {parts[-1]}" if len(parts) > 1 else str(dataset)


def dataset_name(path: Path, obs: pd.DataFrame | None = None) -> str:
    """Study ID if present (one study per file), else the file name."""
    if obs is not None:
        c = resolve_columns(obs)["study_id"]
        if c and obs[c].nunique() == 1:
            return str(obs[c].iloc[0])
    return path.stem


def audit_file(path: Path) -> tuple[pd.DataFrame, dict]:
    """Donor table + dataset summary for one h5ad file."""
    obs = io_utils.read_obs(path)
    cols = resolve_columns(obs)
    ds = dataset_name(path, obs)

    def col(k, default="unknown"):
        c = cols[k]
        return obs[c].astype(str) if c else pd.Series(default, index=obs.index)

    df = pd.DataFrame({
        "dataset": ds,
        "file": path.stem,
        "donor_id": col("donor_id"),
        "sample_id": col("sample_id"),
        "age_raw": col("age_years"),
        "age_range": col("age_range"),
        "sex": col("sex"),
        "region_1": col("region_1"),
        "region_2": col("region_2"),
        "region_3": col("region_3"),
        "technology": col("technology"),
        "suspension": col("suspension"),
        "disease": col("disease"),
        "site_condition": col("site_condition"),
        "sample_source": col("sample_source"),
        "is_fibroblast": col("cell_type", "").str.contains(FIBROBLAST_PATTERN),
    })

    def first_unique(s):  # value if constant within donor, else "mixed"
        u = s.unique()
        return u[0] if len(u) == 1 else "mixed:" + ";".join(sorted(map(str, u))[:4])

    donors = (df.groupby("donor_id", observed=True)
                .agg(n_cells=("dataset", "size"), n_fibroblasts=("is_fibroblast", "sum"),
                     n_samples=("sample_id", "nunique"),
                     **{c: (c, first_unique) for c in
                        ["dataset", "file", "age_raw", "age_range", "sex", "region_1", "region_2",
                         "region_3", "technology", "suspension", "disease", "site_condition",
                         "sample_source"]})
                .reset_index())
    donors["age_years"] = donors["age_raw"].map(parse_age)
    rng = donors["age_range"].map(parse_age_range)
    donors["age_range_low"] = [r[0] for r in rng]
    donors["age_range_high"] = [r[1] for r in rng]
    # Age source: exact years > range midpoint (flagged) > unknown
    mid = donors[["age_range_low", "age_range_high"]].mean(axis=1, skipna=False)
    donors["age_source"] = np.where(donors["age_years"].notna(), "years",
                                    np.where(mid.notna(), "range_midpoint", "unknown"))
    donors["age_used"] = donors["age_years"].fillna(mid)
    donors["age_group"] = donors["age_used"].map(age_group)
    donors["donor_key"] = donor_key(donors["dataset"], donors["donor_id"])

    # Raw-count check on every candidate matrix
    locs = io_utils.matrix_locations(path)  # Skin Explorer: no X, layers/raw_counts + layers/normalized
    shape = io_utils.matrix_shape(path, locs[0])
    checks = [io_utils.count_check(path, loc) for loc in locs]
    count_locs = [c["loc"] for c in checks if c["is_counts"]]
    summary = {
        "dataset": ds,
        "file": path.stem,
        "n_cells": shape[0],
        "n_genes": shape[1],
        "n_donors": donors["donor_id"].nunique(),
        "n_donors_age_years": int((donors["age_source"] == "years").sum()),
        "n_donors_age_range_only": int((donors["age_source"] == "range_midpoint").sum()),
        "age_min": donors["age_used"].min(),
        "age_max": donors["age_used"].max(),
        "n_pediatric": int((donors["age_group"] == "pediatric").sum()),
        "n_young": int((donors["age_group"] == "young").sum()),
        "n_middle": int((donors["age_group"] == "middle").sum()),
        "n_old": int((donors["age_group"] == "old").sum()),
        "n_fibroblasts": int(df["is_fibroblast"].sum()),
        "sex": ";".join(sorted(donors["sex"].astype(str).unique())),
        "region_1": ";".join(sorted(donors["region_1"].astype(str).unique())),
        "technology": ";".join(sorted(donors["technology"].astype(str).unique())),
        "disease": ";".join(sorted(donors["disease"].astype(str).unique())),
        "site_condition": ";".join(sorted(donors["site_condition"].astype(str).unique())),
        "n_samples": int(df["sample_id"].nunique()),
        "raw_count_locations": ";".join(count_locs) or "NONE",
        "matrix_locations": ";".join(c["loc"] for c in checks),
        "max_value_per_location": ";".join(f'{c["loc"]}={c["max"]:g}' for c in checks),
        "columns_missing": ";".join(k for k, v in cols.items() if v is None),
    }
    return donors, summary


def audit_all(files: list[Path] | None = None, verbose: bool = True):
    files = files or config.h5ad_files()
    donor_tables, summaries = [], []
    for p in files:
        if verbose:
            print(f"auditing {p.name} ...", flush=True)
        d, s = audit_file(p)
        donor_tables.append(d)
        summaries.append(s)
    donors = pd.concat(donor_tables, ignore_index=True)
    datasets = pd.DataFrame(summaries)
    datasets.insert(1, "short_name", datasets["dataset"].map(short_name))
    datasets["age_labels_excluded"] = datasets["dataset"].isin(config.AGE_LABEL_EXCLUDED_DATASETS)
    datasets["age_coverage"] = datasets["dataset"].map(age_coverage(donors))
    datasets["wide_age"] = datasets["age_coverage"] == "wide"
    datasets["fibroblast_analysis"] = datasets["n_fibroblasts"] >= config.MIN_FIBROBLASTS
    return donors, datasets
