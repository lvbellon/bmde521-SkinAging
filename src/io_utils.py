"""Light-weight readers for large h5ad files.

These functions read only `obs`, `var` or a few rows of a matrix with h5py, so a
metadata audit over all 24 datasets does not load ~640k x 30k expression values.
"""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

try:  # anndata >= 0.11
    from anndata.io import read_elem
except ImportError:  # older anndata
    from anndata.experimental import read_elem


def read_obs(path: Path) -> pd.DataFrame:
    with h5py.File(path, "r") as f:
        return read_elem(f["obs"])


def read_var(path: Path) -> pd.DataFrame:
    with h5py.File(path, "r") as f:
        return read_elem(f["var"])


def matrix_locations(path: Path) -> list[str]:
    """All places a count matrix could live: X, raw/X, layers/*."""
    locs = []
    with h5py.File(path, "r") as f:
        if "X" in f:
            locs.append("X")
        if "raw" in f and "X" in f["raw"]:
            locs.append("raw/X")
        if "layers" in f:
            locs += [f"layers/{k}" for k in f["layers"].keys()]
    return locs


def _first_rows_values(elem, n_rows: int) -> np.ndarray:
    """Non-zero values of the first n_rows of a dense or CSR/CSC matrix."""
    if isinstance(elem, h5py.Dataset):  # dense
        return np.asarray(elem[:n_rows]).ravel()
    enc = elem.attrs.get("encoding-type", "")
    if enc == "csr_matrix":
        indptr = elem["indptr"][: n_rows + 1]
        return np.asarray(elem["data"][indptr[0]:indptr[-1]])
    # csc or unknown sparse: take the first block of stored values
    return np.asarray(elem["data"][: 200_000])


def count_check(path: Path, loc: str, n_rows: int = 2000) -> dict:
    """Is the matrix at `loc` raw counts? (non-negative integers, large max)."""
    with h5py.File(path, "r") as f:
        vals = _first_rows_values(f[loc], n_rows)
    vals = vals[vals != 0]
    if vals.size == 0:
        return {"loc": loc, "is_counts": False, "max": 0.0, "frac_int": np.nan}
    frac_int = float(np.mean(np.isclose(vals, np.round(vals))))
    return {
        "loc": loc,
        "is_counts": bool(frac_int > 0.999 and vals.min() >= 0 and vals.max() > 20),
        "max": float(vals.max()),
        "frac_int": frac_int,
    }


def matrix_shape(path: Path, loc: str = "X") -> tuple[int, int]:
    with h5py.File(path, "r") as f:
        elem = f[loc]
        if isinstance(elem, h5py.Dataset):
            return tuple(elem.shape)
        return tuple(elem.attrs["shape"])
