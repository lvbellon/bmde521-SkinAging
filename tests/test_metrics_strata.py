import numpy as np
import pandas as pd

from src import metrics


def test_age_regression_permutation_strata_keeps_sex():
    rng = np.random.default_rng(0)
    people = [f"p{i}" for i in range(12)]
    sex = pd.Series(["F"] * 6 + ["M"] * 6, index=people)
    ages = dict(zip(people, [20, 30, 40, 50, 60, 70, 25, 35, 45, 55, 65, 75]))
    rows = []
    for p in people:
        for _ in range(25):
            rows.append(dict(dataset="D", cell_type="Fib", donor_key=p, age_used=ages[p]))
    obs = pd.DataFrame(rows)
    z = rng.normal(size=(len(obs), 3)) + obs.age_used.values[:, None] / 50
    groups = pd.DataFrame({"dataset": ["D"], "cell_type": ["Fib"]})
    seen = []
    orig = metrics._lodo_predicted_age

    def spy(zz, a, donors):
        seen.append(pd.Series(a, index=donors).groupby(level=0).first())
        return orig(zz, a, donors)

    metrics._lodo_predicted_age = spy
    try:
        metrics.age_regression_permutation(obs, z, groups, "D", n_perm=5, strata=sex)
    finally:
        metrics._lodo_predicted_age = orig
    for s in seen[1:]:
        assert set(s[sex[sex == "F"].index]) == {20, 30, 40, 50, 60, 70}
        assert set(s[sex[sex == "M"].index]) == {25, 35, 45, 55, 65, 75}
