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


def read_csr_rows(path: Path, loc: str, rows: np.ndarray, cols: np.ndarray | None = None,
                  chunk_rows: int = 20000):
    """Rows `rows` (sorted int array) of a CSR matrix stored at `loc`, optionally
    only columns `cols`, as a scipy CSR matrix. Reads the file in row chunks, so
    memory stays at one chunk + the result."""
    import scipy.sparse as sp
    rows = np.asarray(rows, dtype=np.int64)
    assert np.all(np.diff(rows) > 0), "rows must be sorted and unique"
    parts = []
    with h5py.File(path, "r") as f:
        g = f[loc]
        assert g.attrs["encoding-type"] == "csr_matrix", f"{loc} is not CSR"
        n_cols = int(g.attrs["shape"][1])
        indptr = g["indptr"][:]
        for start in range(0, len(rows), chunk_rows):
            r = rows[start:start + chunk_rows]
            a, b = int(r[0]), int(r[-1]) + 1
            lo, hi = indptr[a], indptr[b]
            block = sp.csr_matrix((g["data"][lo:hi], g["indices"][lo:hi], indptr[a:b + 1] - lo),
                                  shape=(b - a, n_cols))[r - a]
            parts.append(block[:, cols] if cols is not None else block)
    return sp.vstack(parts, format="csr")
