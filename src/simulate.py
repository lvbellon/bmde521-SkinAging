"""Simulation of a known age effect in real counts (code_agent_handoff.md, section 7a: the main age measure).

| Step | Function | What it does |
|---|---|---|
| 1 | `assign_sim_age` | Gives every donor a synthetic young / old label (unrelated to real age) at one confounding level |
| 2 | `choose_effect_genes` | Picks the affected genes and their true log2 fold changes (LFC) |
| 3 | `inject_effect` | Binomial thinning of raw counts in the affected cell type (the counts stay real counts) |

Confounding levels (how much simulated age is tied to dataset):

| Level | Datasets outside the control pool |
|---|---|
| balanced | every dataset: half of its donors old |
| partial | one third all old, one third all young, one third mixed (half old) |
| full | half of the datasets all old, half all young (age = dataset) |

The **control pool** (CellANOVA's young-only datasets) is always all young, in every level.

Thinning (Gerard 2020, seqgendiff idea): to make gene g higher in old cells by LFC > 0, counts of g in **young**
cells of the affected cell type are thinned with p = 2^-LFC; to make it lower (LFC < 0), counts in **old** cells
are thinned with p = 2^LFC. Only removing counts keeps a realistic count distribution.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config

LEVELS = ["balanced", "partial", "full"]


def assign_sim_age(obs: pd.DataFrame, level: str, control_pool: list[str], seed: int = config.SEED) -> pd.Series:
    """Synthetic age group ('young' / 'old') per donor_key."""
    rng = np.random.default_rng(seed)
    donors = obs.drop_duplicates("donor_key")[["donor_key", "dataset"]].astype(str)
    out = pd.Series("young", index=donors.donor_key.values, name="sim_age")
    others = sorted(set(donors.dataset) - set(control_pool))
    others = list(rng.permutation(others))
    if level == "balanced":
        mode = {d: "mixed" for d in others}
    elif level == "partial":
        k = len(others) // 3
        mode = {**{d: "old" for d in others[:k]}, **{d: "young" for d in others[k:2 * k]},
                **{d: "mixed" for d in others[2 * k:]}}
    elif level == "full":
        k = len(others) // 2
        mode = {**{d: "old" for d in others[:k]}, **{d: "young" for d in others[k:]}}
    else:
        raise ValueError(level)
    for d, m in mode.items():
        keys = donors.donor_key[donors.dataset == d].values
        if m == "old":
            out[keys] = "old"
        elif m == "mixed":
            keys = rng.permutation(keys)
            out[keys[: len(keys) // 2]] = "old"   # odd number of donors: one more young
    return out


def choose_effect_genes(X, cell_mask: np.ndarray, var_names, n_genes: int = 100, lfc_range=(0.5, 1.5),
                        min_mean: float = 0.1, seed: int = config.SEED) -> pd.DataFrame:
    """Random genes among those expressed in the affected cell type (mean raw count >= min_mean);
    half up, half down. Returns a table: gene, lfc (true log2 fold change, old vs young), for ALL genes (0 = unaffected)."""
    rng = np.random.default_rng(seed)
    mean = np.asarray(X[cell_mask].mean(axis=0)).ravel()
    cand = np.where(mean >= min_mean)[0]
    pick = rng.choice(cand, n_genes, replace=False)
    lfc = rng.uniform(*lfc_range, n_genes) * np.repeat([1, -1], [n_genes - n_genes // 2, n_genes // 2])
    truth = pd.DataFrame({"gene": np.asarray(var_names), "lfc": 0.0, "mean_count": mean})
    truth.loc[pick, "lfc"] = lfc
    return truth


def inject_effect(X: sp.csr_matrix, cell_mask: np.ndarray, is_old: np.ndarray, truth: pd.DataFrame,
                  seed: int = config.SEED) -> sp.csr_matrix:
    """Return a copy of the raw counts with the effect added (binomial thinning)."""
    rng = np.random.default_rng(seed)
    X = sp.csc_matrix(X, dtype=np.float32, copy=True)
    for j in np.where(truth.lfc.values != 0)[0]:
        lfc = truth.lfc.values[j]
        thin_cells = cell_mask & (~is_old if lfc > 0 else is_old)
        start, end = X.indptr[j], X.indptr[j + 1]
        rows = X.indices[start:end]
        sel = thin_cells[rows]
        if sel.any():
            vals = X.data[start:end]
            vals[sel] = rng.binomial(vals[sel].astype(np.int64), 2.0 ** -abs(lfc)).astype(np.float32)
    X.eliminate_zeros()
    return X.tocsr()
