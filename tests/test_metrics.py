"""Checks for the age-signal metric on synthetic data (run: python -m pytest tests)."""
import numpy as np
import pandas as pd

from src import metrics


def _toy(effect: float, n_donors_per_group=4, cells=60, dim=10, seed=0):
    """One dataset, one cell type; each donor has its own random offset (donor effect);
    old donors are shifted by `effect` along dimension 0 (age effect)."""
    rng = np.random.default_rng(seed)
    rows, z = [], []
    for g in ("young", "old"):
        for i in range(n_donors_per_group):
            offset = rng.normal(0, 1.0, dim)
            if g == "old":
                offset[0] += effect
            z.append(offset + rng.normal(0, 1.0, (cells, dim)))
            split = "test" if i == 0 else "train"
            rows += [dict(dataset="D", cell_type="Fib", donor_key=f"{g}{i}", age_group=g,
                          age_label_ok=True, split=split)] * cells
    return pd.DataFrame(rows), np.vstack(z)


def _auc(obs, z, **kw):
    groups = metrics.eligible_groups(obs, ["D"])
    return metrics.age_signal(obs, z, groups, **kw)["cell_auc"].iloc[0]


def test_planted_age_signal_is_found():
    obs, z = _toy(effect=4.0)
    assert _auc(obs, z, scheme="all_donors") > 0.9
    assert _auc(obs, z, scheme="test_donors") > 0.9


def test_no_age_signal_is_near_chance():
    aucs = [_auc(*_toy(effect=0.0, seed=s), scheme="all_donors") for s in range(5)]
    assert abs(np.mean(aucs) - 0.5) < 0.15


def test_shuffled_control_removes_signal():
    obs, z = _toy(effect=4.0)
    assert abs(_auc(obs, z, scheme="all_donors", shuffle=True, n_shuffles=10) - 0.5) < 0.2


def test_calibrated_score():
    assert metrics.calibrated_score(0.5, 0.5, 0.8) == 0.0
    assert metrics.calibrated_score(0.8, 0.5, 0.8) == 1.0


def test_exact_permutation_enumerates_all_labellings():
    from math import comb
    rng = np.random.default_rng(1)
    rows = [dict(dataset="D", cell_type=ct, donor_key=f"d{i}", age_group="old" if i < 3 else "young",
                 age_label_ok=True, split="train") for i in range(7) for ct in ["A", "B"] for _ in range(15)]
    obs = pd.DataFrame(rows)
    z = rng.normal(size=(len(obs), 4)) + (obs.age_group == "old").values[:, None]   # real age signal
    groups = metrics.eligible_groups(obs, ["D"])
    perm = metrics.exact_permutation(obs, z, groups, "D")
    assert len(perm) == comb(7, 3) and perm.observed.sum() == 1
    ob = perm[perm.observed].iloc[0]
    assert ob.cell_auc > 0.8 and (perm.cell_auc >= ob.cell_auc).mean() <= 2 / len(perm)
    p = metrics.pooled_permutation_p({"D": perm.cell_auc.values}, {"D": ob.cell_auc}, n=2000)
    assert p < 0.05


def test_age_regression_finds_continuous_age():
    rng = np.random.default_rng(2)
    ages = {f"d{i}": a for i, a in enumerate([20, 25, 30, 38, 45, 52, 61, 66, 72, 80])}
    rows = [dict(dataset="D", cell_type="A", donor_key=d, age_used=float(a), age_group="old" if a >= 60 else
                 ("young" if a < 40 else "middle"), age_label_ok=a < 40 or a >= 60, split="train")
            for d, a in ages.items() for _ in range(20)]
    obs = pd.DataFrame(rows)
    z = rng.normal(size=(len(obs), 3)) + obs.age_used.values[:, None] / 20      # age signal in every dimension
    groups = metrics.eligible_groups(obs, ["D"])
    r = metrics.age_regression_permutation(obs, z, groups, "D", n_perm=50)
    ob = r[r.observed].iloc[0]
    assert ob.n_donors_max == 10                 # middle-aged donors are used
    assert ob.spearman > 0.8 and (r[~r.observed].spearman >= ob.spearman).mean() < 0.05
