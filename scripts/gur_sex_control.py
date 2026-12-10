"""Amendment 8 (pre-registered 2026-12-09 in the outline doc): sex as a positive control for the person-level test.

Same test as the age score (gur_women_eval.py), with sex as the trait. Old people are left out because all 7 are women.

| Item | Choice |
|---|---|
| people | Gur people under 60 (young + middle): 35 women, 11 men |
| score | leave-pair-out AUC over all (woman, man) pairs; probe trained on the other people (metrics._pair_auc); linear main, kNN sensitivity |
| null | 200 permutations of sex among the same people, 30 random pairs each (linear; Gur-alone PCA and scVI seed 0) |
| CI | 4,000 bootstraps of women and men over the fixed pair matrix (seeds averaged per family) |

Output: results/tables/gur_sex_control.csv (one row per family x probe) and gur_sex_control_pairs.pkl (pair matrices).
Usage: python scripts/gur_sex_control.py
"""
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config, gur, metrics  # noqa: E402

GUR = "Gur_2022_external"
FAMILIES = {"Gur alone (PCA 50)": ["reference_gur_pca50"], "No integration (PCA)": ["unintegrated_pca_d10"],
            "Harmony": ["harmony_d10_s0", "harmony_d10_s1", "harmony_d10_s2"],
            "scVI": ["scvi_seed0", "scvi_seed1", "scvi_seed2"], "CellANOVA": ["cellanova_d10"],
            "scCobra": ["sccobra_s0", "sccobra_s1", "sccobra_s2"], "Geneformer (768-d)": ["geneformer_d768"],
            "scVI-Age v2": ["scvi_age2_la10_ad0", "scvi_age2_la10_ad0_s1", "scvi_age2_la10_ad0_s2"]}
NULL_FOR = {"reference_gur_pca50", "scvi_seed0"}
T = config.TABLE_DIR
CACHE = T / "gur_sex_control_pairs.pkl"


def boot(mats, ia, ib, n=4000, seed=0):
    """mats: list of (n_women x n_men) 0/1 matrices (one per seed) -> percentile CI of the seed-mean AUC."""
    rng = np.random.default_rng(seed)
    M = np.mean(mats, axis=0)
    out = np.empty(n)
    for k in range(n):
        r = rng.integers(len(ia), size=len(ia))
        c = rng.integers(len(ib), size=len(ib))
        out[k] = M[np.ix_(r, c)].mean()
    return M.mean(), *np.percentile(out, [2.5, 97.5]), out


def main(n_perm=200, null_pairs=30):
    adata = ad.read_h5ad(config.GUR_DATA)
    obs = gur.to_person_level(adata.obs)
    g = obs.dataset.astype(str).values == GUR
    lab = obs[g].drop_duplicates("donor_key").set_index("donor_key")
    under60 = lab.index[lab.age_group.astype(str).isin(["young", "middle"])].values
    sex = lab.sex.astype(str)
    women = np.array(sorted(set(under60) & set(sex.index[sex == "female"])))
    men = np.array(sorted(set(under60) & set(sex.index[sex == "male"])))
    print(f"women {len(women)}, men {len(men)}, pairs {len(women) * len(men)}", flush=True)

    embs = {}
    zr, names = metrics.reference_embeddings(adata, [GUR], n_pcs=50)[GUR]
    embs["reference_gur_pca50"] = (zr, obs.loc[names])
    for runs in FAMILIES.values():
        for m in runs:
            if m == "reference_gur_pca50":
                continue
            f = config.GUR_EMB / f"{m}.npy"
            embs[m] = (pd.DataFrame(np.load(f), index=np.load(config.GUR_EMB / f"{m}.obs_names.npy"))
                       .reindex(obs.index).values, obs)

    cache = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else {}
    rng = np.random.default_rng(config.SEED)
    nulls = {}
    for name, (z_all, o_all) in embs.items():
        is_g = o_all.dataset.astype(str).values == GUR
        zg, dg = z_all[is_g], o_all.donor_key.values[is_g].astype(str)
        k = np.isin(dg, under60)
        z, d = zg[k], dg[k]
        y = np.isin(d, men).astype(int)
        for probe in ("linear", "knn"):
            if (name, probe) in cache:
                continue
            t = time.time()
            metrics.set_probe(probe)
            M = np.zeros((len(women), len(men)))
            for i, a in enumerate(women):
                for j, b in enumerate(men):
                    M[i, j] = metrics._pair_auc(z, y, d, ~np.isin(d, [a, b]), a, b, config.SEED)[1]
            cache[(name, probe)] = M
            CACHE.write_bytes(pickle.dumps(cache))
            print(time.strftime("%H:%M:%S"), name, probe, round(M.mean(), 3), f"{time.time() - t:.0f}s", flush=True)
        if name in NULL_FOR:
            metrics.set_probe("linear")
            nl = []
            for _ in range(n_perm):
                pm = rng.choice(np.concatenate([women, men]), len(men), replace=False)
                pw = np.setdiff1d(np.concatenate([women, men]), pm)
                yp = np.isin(d, pm).astype(int)
                sub = [(pw[i], pm[j]) for i, j in zip(rng.integers(len(pw), size=null_pairs),
                                                     rng.integers(len(pm), size=null_pairs))]
                nl.append(np.mean([metrics._pair_auc(z, yp, d, ~np.isin(d, [a, b]), a, b, config.SEED)[1]
                                   for a, b in sub]))
            nulls[name] = np.array(nl)
        metrics.set_probe("linear")

    rows = []
    ref = {p: boot([cache[("reference_gur_pca50", p)]], women, men)[3] for p in ("linear", "knn")}
    for fam, runs in FAMILIES.items():
        for probe in ("linear", "knn"):
            auc, lo, hi, bs = boot([cache[(m, probe)] for m in runs], women, men)
            row = dict(family=fam, probe=probe, n_runs=len(runs), auc=auc, ci_lo=lo, ci_hi=hi,
                       diff_vs_ref=auc - ref[probe].mean() if fam != "Gur alone (PCA 50)" else np.nan)
            if fam != "Gur alone (PCA 50)":
                dd = bs - ref[probe]            # same bootstrap seed -> same resamples -> paired difference
                row.update(diff_lo=np.percentile(dd, 2.5), diff_hi=np.percentile(dd, 97.5))
            null_run = next((m for m in runs if m in NULL_FOR), None)
            if probe == "linear" and null_run:
                nl = nulls[null_run]
                ob = cache[(null_run, "linear")].mean()
                row.update(null_mean=nl.mean(), p_perm=((nl >= ob - 1e-12).sum() + 1) / (len(nl) + 1))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(T / "gur_sex_control.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
