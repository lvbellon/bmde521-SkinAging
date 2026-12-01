"""Checks for the simulation code (run: python -m pytest tests)."""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src import simulate


def _obs(n_datasets=8, donors=4, cells=5):
    rows = [dict(dataset=f"D{d}", donor_key=f"D{d}|{i}") for d in range(n_datasets) for i in range(donors)
            for _ in range(cells)]
    return pd.DataFrame(rows)


def test_confounding_levels():
    obs = _obs()
    pool = ["D0"]
    for level in simulate.LEVELS:
        age = simulate.assign_sim_age(obs, level, pool)
        per_ds = obs.drop_duplicates("donor_key").assign(old=lambda x: x.donor_key.map(age) == "old") \
                    .groupby("dataset").old.mean()
        assert per_ds["D0"] == 0                      # control pool always young
        others = per_ds.drop("D0")
        if level == "balanced":
            assert (others == 0.5).all()
        if level == "full":
            assert set(others) == {0.0, 1.0}
        if level == "partial":
            assert {0.0, 0.5, 1.0} <= set(others)


def test_thinning_direction_and_counts():
    rng = np.random.default_rng(0)
    n, g = 400, 30
    X = sp.csr_matrix(rng.poisson(20, (n, g)).astype(np.float32))
    cell_mask = np.arange(n) < 300                    # affected cell type
    is_old = np.arange(n) % 2 == 0
    truth = pd.DataFrame({"gene": range(g), "lfc": 0.0})
    truth.loc[0, "lfc"], truth.loc[1, "lfc"] = 1.0, -1.0
    Y = simulate.inject_effect(X, cell_mask, is_old, truth).toarray()
    Xd = X.toarray()
    assert (Y <= Xd).all() and np.allclose(Y, np.rint(Y))   # only removes counts, stays integer
    assert np.allclose(Y[:, 2:], Xd[:, 2:])                  # unaffected genes unchanged
    assert np.allclose(Y[~cell_mask], Xd[~cell_mask])        # other cell types unchanged
    m = cell_mask
    up = np.log2(Y[m & is_old, 0].mean() / Y[m & ~is_old, 0].mean())
    down = np.log2(Y[m & is_old, 1].mean() / Y[m & ~is_old, 1].mean())
    assert abs(up - 1.0) < 0.15 and abs(down + 1.0) < 0.15
