"""Main Gur score, sex-controlled (2026-12-08, after the code review): young vs old among WOMEN only.

Why: all 7 old Gur people are women and 6 of the 23 young are men; embeddings encode sex, so a "young man vs old woman"
pair is separable by sex alone (donor AUC 0.95 for both scVI and scVI-Age v2 on those pairs). Every reported Gur
young/old number is therefore computed on women only, with a within-sex null.

| Metric | How |
|---|---|
| auc_women | all 17 x 7 = 119 pairs (young woman, old woman); for each pair the probe is trained on every OTHER young or old person (men included) and the pair counts as correct when the old woman's mean prediction is higher (donor AUC, as evaluate_gur.py) |
| null (within sex) | old labels permuted among the 24 women (men stay young); per permutation the same score on `--null-pairs` random pairs (fewer pairs than the observed 119 -> wider null -> conservative p); `--n-perm` permutations; p = (1 + #null >= observed) / (1 + n) |
| spearman (linear only) | all 53 people, leave-one-person-out ridge (metrics.age_regression_permutation), ages permuted WITHIN SEX |
Probes: linear (logistic) and kNN (k = 30), metrics.set_probe. Reference: Gur alone, PCA 50 of log-normalised counts.
Output: results/tables/gur_women[_<variant>].csv (one row per method x probe; existing rows are skipped).
Usage: python scripts/gur_women_eval.py [--methods ...] [--null-methods regex] [--n-perm 200] [--null-pairs 30]
"""
import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config, gur, metrics  # noqa: E402

GUR = "Gur_2022_external"
DATA, EMB = config.GUR_DATA, config.GUR_EMB
COLS = ["method", "probe", "auc_women", "null_mean", "null_sd", "p", "spearman", "spearman_null_mean", "spearman_p",
        "seconds"]
OUT = config.TABLE_DIR / (f"gur_women_{config.GUR_VARIANT}.csv" if config.GUR_VARIANT else "gur_women.csv")


def pair_donor_auc(z, y, donors, pairs, seed=config.SEED):
    return float(np.mean([metrics._pair_auc(z, y, donors, ~np.isin(donors, [a, b]), a, b, seed)[1] for a, b in pairs]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=None, help="default: every embedding in the folder")
    ap.add_argument("--null-methods", default=".*", help="regex: methods that also get the permutation null")
    ap.add_argument("--probes", nargs="*", default=["linear", "knn"])
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--null-pairs", type=int, default=30)
    ap.add_argument("--no-reference", action="store_true")
    args = ap.parse_args()

    adata = ad.read_h5ad(DATA, backed=None if not args.no_reference else "r")
    obs = gur.to_person_level(adata.obs)
    g = obs.dataset.astype(str).values == GUR
    lab = obs[g].drop_duplicates("donor_key").set_index("donor_key")
    grp, sex = lab.age_group.astype(str), lab.sex.astype(str)
    women = grp.index[(sex == "female") & grp.isin(["young", "old"])].values
    old = grp.index[grp == "old"].values
    assert set(old) <= set(women), "an old person is not a woman: revisit the design"
    young_w = np.setdiff1d(women, old)
    pairs = [(a, b) for a in young_w for b in old]
    donors_g = obs.donor_key.values[g].astype(str)
    keep = np.isin(donors_g, grp.index[grp.isin(["young", "old"])].values)
    dd = donors_g[keep]
    y = np.isin(dd, old).astype(int)
    rng = np.random.default_rng(config.SEED)
    perms = []
    for _ in range(args.n_perm):
        o = rng.choice(women, len(old), replace=False)
        yw = np.setdiff1d(women, o)
        sub = [(yw[i], o[j]) for i, j in zip(rng.integers(len(yw), size=args.null_pairs),
                                             rng.integers(len(o), size=args.null_pairs))]
        perms.append((np.isin(dd, o).astype(int), sub))
    # continuous age: within-sex permutations, done by permuting inside each sex and handing the result over
    groups = metrics.eligible_groups(obs, [GUR])
    print(f"women: {len(young_w)} young, {len(old)} old -> {len(pairs)} pairs; {args.n_perm} within-sex permutations",
          flush=True)

    methods = args.methods or sorted(f.name[:-4] for f in EMB.glob("*.npy")
                                     if not f.name.endswith(".obs_names.npy") and "smoke" not in f.name)
    embs = {}
    for m in methods:
        f = EMB / f"{m}.npy"
        if f.exists():
            embs[m] = (pd.DataFrame(np.load(f), index=np.load(EMB / f"{m}.obs_names.npy")).reindex(obs.index).values,
                       obs)
    if not args.no_reference:
        zr, names = metrics.reference_embeddings(adata, [GUR], n_pcs=50)[GUR]
        embs = {"reference_gur_pca50": (zr, obs.loc[names]), **embs}

    done = set()
    if OUT.exists():
        prev = pd.read_csv(OUT)
        done = set(zip(prev.method, prev.probe))
    null_re = re.compile(args.null_methods)
    for name, (z_all, o_all) in embs.items():
        is_g = o_all.dataset.astype(str).values == GUR
        zg = z_all[is_g]
        dg = o_all.donor_key.values[is_g].astype(str)
        kk = np.isin(dg, grp.index[grp.isin(["young", "old"])].values)
        zz, d2 = zg[kk], dg[kk]
        assert (d2 == dd).all() or name == "reference_gur_pca50"
        y2 = np.isin(d2, old).astype(int)
        for probe in args.probes:
            if (name, probe) in done:
                continue
            t = time.time()
            metrics.set_probe(probe)
            row = dict(method=name, probe=probe, auc_women=pair_donor_auc(zz, y2, d2, pairs))
            if null_re.fullmatch(name):
                nl = np.array([pair_donor_auc(zz, np.isin(d2, dd[ys == 1]).astype(int), d2, sp) for ys, sp in perms])
                row.update(null_mean=nl.mean(), null_sd=nl.std(),
                           p=((nl >= row["auc_women"] - 1e-12).sum() + 1) / (len(nl) + 1))
            if probe == "linear":
                reg = within_sex_regression(o_all, z_all, groups, sex, args.n_perm)
                ob = reg[reg.observed].iloc[0].spearman
                nl2 = reg[~reg.observed].spearman.values
                row.update(spearman=ob, spearman_null_mean=nl2.mean(),
                           spearman_p=((nl2 >= ob - 1e-12).sum() + 1) / (len(nl2) + 1))
            metrics.set_probe("linear")
            row["seconds"] = round(time.time() - t)
            # fixed column order: rows with / without a null or Spearman must line up when appended
            pd.DataFrame([row]).reindex(columns=COLS).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            print(time.strftime("%H:%M:%S"), {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v)
                                              for k, v in row.items()},
                  flush=True)


def within_sex_regression(obs, z, groups, sex, n_perm):
    """metrics.age_regression_permutation with person ages permuted inside each sex."""
    return metrics.age_regression_permutation(obs, z, groups, GUR, n_perm=n_perm, strata=sex)


if __name__ == "__main__":
    main()
