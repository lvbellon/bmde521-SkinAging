"""Amendment 15 checks: subsample totals are equal across confounding levels; the within-dataset AUC ignores any
constant shift of one dataset's scores (so a leftover dataset effect cannot help the score)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bc", ROOT / "scripts" / "blood_confounding.py")
bc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bc)


def test_level_counts_keep_totals():
    tot = {}
    for level in bc.LEVELS:
        c = pd.Series(bc.level_counts(level))
        c.index = pd.MultiIndex.from_tuples(c.index, names=["dataset", "sex", "group"])
        tot[level] = (c.sum(), c.groupby("group").sum().to_dict(), c.groupby("sex").sum().to_dict(),
                      c.groupby("dataset").sum().to_dict())
    assert len({repr(v) for v in tot.values()}) == 1, tot
    s = pd.Series(bc.level_counts("strong"))
    assert s[("OneK1K", "female", "old")] == 54 and s[("AIDA", "male", "old")] == 4


@pytest.mark.skipif(not (bc.CONF / "strong_s0.csv").exists(), reason="subsamples not built")
def test_saved_subsamples_keep_totals():
    sizes = set()
    for level in bc.LEVELS:
        for draw in bc.DRAWS:
            p = bc.people(bc.tag(level, draw))
            assert p.person.is_unique
            sizes.add((len(p), (p.age_group == "old").sum(), (p.sex == "female").sum(),
                       (p.dataset == bc.DS1).sum()))
            assert p[["r0", "r1", "r2", "r3", "r4"]].isin(range(bc.FOLDS)).all().all()
    assert sizes == {(316, 100, 180, 158)}


def test_within_auc_ignores_dataset_shift():
    rng = np.random.default_rng(0)
    p = pd.DataFrame({"person": [f"p{i}" for i in range(80)],
                      "dataset": ["OneK1K"] * 40 + ["AIDA"] * 40, "sex": "female",
                      "age_group": (["old"] * 25 + ["young"] * 15) + (["old"] * 5 + ["young"] * 35)})
    s = pd.Series(rng.normal(size=80) + (p.age_group == "old").values, index=p.person.values)
    st = bc.strata_index(p, "female")
    a0 = bc.within_auc(s, st)
    shifted = s.copy()
    shifted[p.person[p.dataset == "AIDA"].values] += 5.0
    assert bc.within_auc(shifted, st) == pytest.approx(a0)
    # sanity: a pooled AUC would change with the shift
    old = (p.age_group == "old").values
    pooled = lambda v: bc._auc(v[old], v[~old])  # noqa: E731
    assert pooled(shifted.values) != pytest.approx(pooled(s.values))
