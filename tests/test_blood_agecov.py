"""Amendment 16 helpers: OLS recovers a known coefficient and refuses a rank-deficient design; the row-wise
Spearman equals scipy's; the within-stratum shuffle keeps each stratum's ages; pseudobulk sums per person."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("ac", ROOT / "scripts" / "blood_agecov.py")
ac = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ac)


def test_ols_recovers_coefficient_and_flags_rank_deficiency():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"female": rng.integers(0, 2, 200), "old": rng.integers(0, 2, 200)})
    Y = 1 + 0.5 * d.female.values[:, None] + np.array([2.0, -1.0, 0.0])[None] * d.old.values[:, None]
    assert np.allclose(ac.ols_coef(Y, d, "old"), [2.0, -1.0, 0.0])
    d["dataset"] = d.old            # age = dataset: not identifiable
    assert np.isnan(ac.ols_coef(Y, d, "old")).all()


def test_spearman_rows_matches_scipy():
    rng = np.random.default_rng(1)
    x, Y = rng.normal(size=50), rng.normal(size=(4, 50))
    Y[0, :5] = 0.0                  # ties
    got = ac.spearman_rows(x, Y)
    assert np.allclose(got, [spearmanr(x, y)[0] for y in Y])


def test_sign_agreement():
    Y = np.array([[3.0, -2.0, 0.1, 0.0]])
    assert ac.sign_agree_rows(np.array([1.0, -1.0, -1.0, 5.0]), Y, top=2)[0] == 1.0
    assert ac.sign_agree_rows(np.array([-1.0, -1.0, 0, 0]), Y, top=2)[0] == 0.5


def test_shuffle_within_keeps_strata():
    rng = np.random.default_rng(2)
    p = pd.DataFrame({"dataset": rng.choice(["A", "B"], 100), "sex": rng.choice(["f", "m"], 100),
                      "age": rng.integers(18, 90, 100).astype(float)})
    s = ac.shuffle_within(p, "age", ["dataset", "sex"], seed=0)
    for _, g in p.groupby(["dataset", "sex"]):
        assert sorted(g.age) == sorted(s.loc[g.index])
    assert (s.values != p.age.values).any()


def test_pseudobulk_sums_per_person():
    X = sp.csr_matrix(np.array([[1, 0], [2, 1], [0, 5]], dtype=float))
    out = ac.pseudobulk(X, np.array(["b", "a", "b"]), ["a", "b"])
    assert np.allclose(out, [[2, 1], [1, 5]])
