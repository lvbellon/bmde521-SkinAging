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
