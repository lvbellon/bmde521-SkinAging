"""Read a GTEx v8 gene-read GCT file with subject ages (decade midpoints)."""
import gzip

import pandas as pd


def read_gtex(gct_path, phenotypes_path, sex=None):
    """Returns (counts: samples x gene symbols, meta: age (decade midpoint), sex)."""
    with gzip.open(gct_path, "rt") as f:
        f.readline(); f.readline()
        df = pd.read_csv(f, sep="\t")
    df = df.drop(columns=[c for c in ("id", "Name") if c in df.columns]).groupby("Description").sum().T
    ph = pd.read_csv(phenotypes_path, sep="\t", index_col=0)
    subj = ["-".join(s.split("-")[:2]) for s in df.index]
    meta = pd.DataFrame({"age": ph.loc[subj, "AGE"].str[:2].astype(int).values + 4.5,
                         "sex": ph.loc[subj, "SEX"].map({1: "male", 2: "female"}).values}, index=df.index)
    if sex is not None:
        keep = meta.sex == sex
        df, meta = df[keep.values], meta[keep]
    return df, meta
