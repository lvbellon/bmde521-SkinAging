"""Gur fibroblast subtype composition vs age at PERSON level (2026-12-08; redo of unagi_composition.py, which used
the 91 samples as donors). Exploratory under the frozen analysis plan.

| Step | How |
|---|---|
| Cells | UNAGI Gur input (15,393 fibroblasts, 12 subtypes = atlas `name.simple`) |
| Person | samples -> 53 people via src/gur.sample_person(); cells of all samples of a person pooled |
| Share | per person, fraction of its fibroblasts in each subtype |
| Test A, all people | Spearman(share, age) over 53 people; null = ages permuted WITHIN sex (2,000 permutations) |
| Test B, women only | Spearman(share, age) over women; null = ages permuted among women |
| Groups | mean share in young (< 40) and old (>= 60) women (the main-endpoint groups) |
| Multiple testing | Benjamini-Hochberg q over the 12 subtypes, per test |
Shares are compositional (one subtype rising forces others down); Spearman on shares is rank-based and reported per
subtype, not as independent findings.
Output: results/tables/composition_person.csv
Usage: python scripts/composition_person.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

from src import config, gur  # noqa: E402

N_PERM = 2000


def spearman_many(x, ages):
    """Spearman of x with each row of ages (n_perm x n)."""
    rx = rankdata(x)
    rx = (rx - rx.mean()) / rx.std()
    ra = np.apply_along_axis(rankdata, 1, np.atleast_2d(ages))
    ra = (ra - ra.mean(1, keepdims=True)) / ra.std(1, keepdims=True)
    return (ra * rx).mean(1)


def permute_within(age, strata, rng):
    out = age.copy()
    for s in np.unique(strata):
        i = np.flatnonzero(strata == s)
        out[i] = age[rng.permutation(i)]
    return out


def main():
    a = ad.read_h5ad(Path.home() / "bmde521_data" / "unagi" / "gur" / "dataset.h5ad", backed="r")
    o = a.obs.copy()
    o["person"] = o.donor.astype(str).map(gur.sample_person())
    assert o.person.notna().all()
    chk = o.groupby("person", observed=True).agg(n_age=("age", "nunique"), n_sex=("sex", "nunique"))
    assert (chk.n_age == 1).all() and (chk.n_sex == 1).all(), "age or sex differs between samples of a person"
    share = pd.crosstab(o.person, o["name.simple"].astype(str), normalize="index")
    people = o.drop_duplicates("person").set_index("person").loc[share.index]
    age = people.age.astype(float).values
    sex = people.sex.astype(str).values
    women = sex == "female"
    young_w, old_w = women & (age < 40), women & (age >= 60)
    print(f"{len(share)} people ({women.sum()} women: {young_w.sum()} young, {old_w.sum()} old)")
    rng = np.random.default_rng(config.SEED)
    null_all = np.array([permute_within(age, sex, rng) for _ in range(N_PERM)])
    null_w = np.array([rng.permutation(age[women]) for _ in range(N_PERM)])
    rows = []
    for s in share.columns:
        x = share[s].values
        r_all, n_all = spearman_many(x, age)[0], spearman_many(x, null_all)
        r_w, n_w = spearman_many(x[women], age[women])[0], spearman_many(x[women], null_w)
        rows.append(dict(subtype=s, cells=int((o["name.simple"].astype(str) == s).sum()),
                         rho_age_all=r_all, p_all=((np.abs(n_all) >= abs(r_all) - 1e-12).sum() + 1) / (N_PERM + 1),
                         rho_age_women=r_w, p_women=((np.abs(n_w) >= abs(r_w) - 1e-12).sum() + 1) / (N_PERM + 1),
                         share_young_women=x[young_w].mean(), share_old_women=x[old_w].mean(),
                         share_men=x[~women].mean()))
    tab = pd.DataFrame(rows)
    tab["q_all"] = multipletests(tab.p_all, method="fdr_bh")[1]
    tab["q_women"] = multipletests(tab.p_women, method="fdr_bh")[1]
    old = config.TABLE_DIR / "unagi_gur_composition.csv"
    if old.exists():
        prev = pd.read_csv(old).set_index("subtype")
        tab["rho_age_samples_old"] = tab.subtype.map(prev.rho_age)
        tab["q_samples_old"] = tab.subtype.map(prev.q_bh)
    tab = tab.sort_values("rho_age_women")
    tab.to_csv(config.TABLE_DIR / "composition_person.csv", index=False)
    pd.set_option("display.width", 250)
    print(tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
