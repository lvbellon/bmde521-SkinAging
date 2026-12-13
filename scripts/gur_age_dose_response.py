"""Amendment 9 (pre-registered 2026-12-09 in the outline doc): does the age signal grow with the age gap?

| Item | Choice |
|---|---|
| people | all 42 Gur women (pairs); the 11 men enter training only |
| prediction | leave-one-person-out ridge on all Gur cells (metrics._lodo_predicted_age, alpha 1, prediction minus training mean) |
| pairs | every pair of women with different ages; correct if the older one has the higher prediction (ties 0.5) |
| bins | gap < 10, 10-19, 20-29, >= 30 years; CI per bin from 4,000 bootstraps of women |
| trend | Spearman(gap, correctness); p from 500 permutations of ages among the 42 women |
| methods | Gur-alone PCA 50, scVI (3 seeds, correctness averaged), CellANOVA |

Output: results/tables/gur_age_dose_response.csv (bins) and gur_age_dose_trend.csv (trend).
Usage: python scripts/gur_age_dose_response.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from src import config, gur, metrics  # noqa: E402

GUR = "Gur_2022_external"
FAMILIES = {"Gur alone (PCA 50)": ["reference_gur_pca50"], "scVI": ["scvi_seed0", "scvi_seed1", "scvi_seed2"],
            "CellANOVA": ["cellanova_d10"]}
BINS = [(0, 10, "<10"), (10, 20, "10-19"), (20, 30, "20-29"), (30, 200, ">=30")]
T = config.TABLE_DIR


def correctness(pred, age, women):
    """n_women x n_women matrix: 1 if the older of (i, j) has the higher prediction, 0.5 tie, nan for equal ages / i=j."""
    p, a = pred.reindex(women).values, age.reindex(women).values
    da, dp = a[:, None] - a[None, :], p[:, None] - p[None, :]
    C = np.where(np.sign(dp) == np.sign(da), 1.0, 0.0)
    C[dp == 0] = 0.5
    C[da == 0] = np.nan
    return C


def summarise(C, gap, idx=None):
    if idx is not None:
        C, gap = C[np.ix_(idx, idx)], gap[np.ix_(idx, idx)]
        same = idx[:, None] == idx[None, :]
        C = np.where(same, np.nan, C)
    iu = np.triu_indices_from(C, 1)
    c, g = C[iu], gap[iu]
    ok = ~np.isnan(c)
    c, g = c[ok], g[ok]
    bins = [np.mean(c[(g >= lo) & (g < hi)]) if np.any((g >= lo) & (g < hi)) else np.nan for lo, hi, _ in BINS]
    return bins, spearmanr(g, c).statistic, c, g


def main(n_perm=500, n_boot=4000):
    adata = ad.read_h5ad(config.GUR_DATA)
    obs = gur.to_person_level(adata.obs)
    g = obs.dataset.astype(str).values == GUR
    lab = obs[g].drop_duplicates("donor_key").set_index("donor_key")
    age = lab.age_used.astype(float)
    sex = lab.sex.astype(str)
    women = np.array(sorted(sex.index[sex == "female"]))
    gap = np.abs(age.reindex(women).values[:, None] - age.reindex(women).values[None, :])

    zr, names = metrics.reference_embeddings(adata, [GUR], n_pcs=50)[GUR]
    embs = {"reference_gur_pca50": (zr, obs.loc[names])}
    for runs in FAMILIES.values():
        for m in runs:
            if m != "reference_gur_pca50":
                embs[m] = (pd.DataFrame(np.load(config.GUR_EMB / f"{m}.npy"),
                                        index=np.load(config.GUR_EMB / f"{m}.obs_names.npy")).reindex(obs.index).values,
                           obs)

    def predict(name, ages):
        z_all, o_all = embs[name]
        is_g = o_all.dataset.astype(str).values == GUR
        d = o_all.donor_key.values[is_g].astype(str)
        return metrics._lodo_predicted_age(z_all[is_g], ages.reindex(d).values, d)

    rng = np.random.default_rng(config.SEED)
    rows, trend = [], []
    for fam, runs in FAMILIES.items():
        Cs = [correctness(predict(m, age), age, women) for m in runs]
        C = np.nanmean(Cs, axis=0) if len(Cs) > 1 else Cs[0]
        C[np.isnan(Cs[0])] = np.nan
        bins, rho, c, gg = summarise(C, gap)
        bs = np.array([summarise(C, gap, rng.integers(len(women), size=len(women)))[0] for _ in range(n_boot)])
        for k, (lo, hi, lab_) in enumerate(BINS):
            n = int(np.sum((gg >= lo) & (gg < hi)))
            rows.append(dict(family=fam, gap=lab_, n_pairs=n, concordance=bins[k],
                             ci_lo=np.nanpercentile(bs[:, k], 2.5), ci_hi=np.nanpercentile(bs[:, k], 97.5)))
        nl = []
        wa = age.reindex(women).values
        for _ in range(n_perm):
            a2 = age.copy()
            a2.loc[women] = rng.permutation(wa)
            Cp = [correctness(predict(m, a2), a2, women) for m in runs]
            Cp = np.nanmean(Cp, axis=0) if len(Cp) > 1 else Cp[0]
            gp = np.abs(a2.reindex(women).values[:, None] - a2.reindex(women).values[None, :])
            nl.append(summarise(Cp, gp)[1])
        nl = np.array(nl)
        trend.append(dict(family=fam, spearman_gap=rho, overall_concordance=float(np.mean(c)), null_mean=nl.mean(),
                          p_perm=((nl >= rho - 1e-12).sum() + 1) / (n_perm + 1), n_pairs=len(c)))
        print(fam, [round(b, 3) for b in bins], round(rho, 3), trend[-1]["p_perm"], flush=True)
    pd.DataFrame(rows).to_csv(T / "gur_age_dose_response.csv", index=False)
    pd.DataFrame(trend).to_csv(T / "gur_age_dose_trend.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(trend).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
