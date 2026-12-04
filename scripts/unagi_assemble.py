"""Run with the UNAGI environment (~/.venvs/unagi, anndata 0.8): build <data>/unagi/<run>/dataset.h5ad from the plain
files written by scripts/prepare_unagi.py, so UNAGI can read them.
Usage: ~/.venvs/unagi/bin/python scripts/unagi_assemble.py gur int_raw int_cellanova int_scviage
"""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path.home() / "bmde521_data" / "unagi"

for run in sys.argv[1:]:
    d = ROOT / "inputs" / run
    X = sp.load_npz(d / "X.npz").tocsr().astype(np.float32)
    obs = pd.read_csv(d / "obs.csv", index_col=0, dtype={"stage": str})
    for c in obs.columns:
        if obs[c].dtype == object:
            obs[c] = obs[c].astype("category")
    var = pd.read_csv(d / "var.csv", index_col=0)
    a = ad.AnnData(X, obs=obs, var=var)
    out = ROOT / run
    out.mkdir(parents=True, exist_ok=True)
    a.write_h5ad(out / "dataset.h5ad")
    print(run, a.shape, "->", out / "dataset.h5ad", "| anndata", ad.__version__)
