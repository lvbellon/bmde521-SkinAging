"""Sensitivity check: is age present in the embeddings but not LINEARLY readable? (decided 2026-12-03, after the
scCobra-Age v2 results; reported as a post-hoc robustness check.)

Every age metric so far reads age out of the embedding with a linear probe (logistic / ridge regression). Here the same
metrics are computed with a linear and a nonlinear probe (gradient-boosted trees, src/metrics.hgb_params) on the SAME
splits, pairs and permutations, so the only difference is the probe. Second nonlinear check, run only if the trees
gain holds (decided 2026-12-03): weighted kNN (metrics.WeightedKNN, k = 30: weighted share of old donors among a cell's
30 nearest training cells, same weights as the other probes); `--probes knn`.

| Metric | Cells | How (both probes) |
|---|---|---|
| wide_test_auc (+ _shuffled) | 4 wide-age datasets, fixed TEST donors | metrics.age_signal(scheme="test_donors"), as in evaluate_scvi_age.py; shuffled: `--n-shuffles-wide` permutations |
| gur_cell_auc, gur_donor_auc (+ gur_cell_auc_shuffled) | Gur 2022 (external) | the 150 young/old donor pairs of evaluate_gur.py (same seed); shuffled: first `--n-shuffles-gur` of its 10 label permutations |
| gur_spearman_cv (+ p) | Gur, all 53 adult people (person level, src/gur.py) | 5-fold donor-grouped CV (not leave-one-donor-out, too slow for trees): donor mean prediction minus training mean age vs true age; p from `--n-perm` permutations of donor ages |

Gur linear AUCs reproduce evaluate_gur.py exactly (same pairs); the Spearman differs from it (5-fold instead of
leave-one-out) and is only compared between probes here.
Reference row: Gur alone, PCA (50 PCs) of log-normalized counts (positive control).
Output: results/tables/nonlinear_probe.csv (one row per method x probe; rows are appended, existing ones skipped).
Usage: OMP_NUM_THREADS=6 python scripts/nonlinear_probe.py [--methods ...] [--probes linear hgb]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from src import config, gur, metrics  # noqa: E402

DATA = config.PROCESSED_DIR / "combined_hvg_gur.h5ad"
EMB = config.PROCESSED_DIR / "embeddings_gur"
GUR = "Gur_2022_external"
OUT = config.TABLE_DIR / "nonlinear_probe.csv"
SEEDS = ("", "_s1", "_s2")
COLUMNS = ["method", "probe", "wide_test_auc", "wide_test_auc_shuffled", "gur_cell_auc", "gur_donor_auc",
           "gur_cell_auc_shuffled", "gur_spearman_cv", "gur_spearman_null_mean", "gur_spearman_p", "seconds"]
# fixed column order: the reference row has no wide-age columns, and appended rows must line up with the header
METHODS = (["unintegrated_pca_d10", "scvi", "sccobra"]
           + [m + s for s in SEEDS for m in ("scvi_age_la0_ad0", "scvi_age2_la10_ad0", "scvi_age2_la10_ad0_shuffled",
                                             "sccobra_age_la0", "sccobra_age2_la10_d0", "sccobra_age2_la10_d10")])


def gur_design(obs, n_pairs=150):
    """Pairs and shuffles exactly as scripts/evaluate_gur.py (same RNG calls in the same order)."""
    rng = np.random.default_rng(config.SEED)
    g = obs.dataset.astype(str).values == GUR
    donors = obs.donor_key.values[g].astype(str)
    lab = obs[g].drop_duplicates("donor_key").set_index("donor_key").age_group.astype(str)
    young, old = lab.index[lab == "young"].values, lab.index[lab == "old"].values
    all_pairs = [(a, b) for a in young for b in old]
    pairs = [all_pairs[i] for i in rng.choice(len(all_pairs), min(n_pairs, len(all_pairs)), replace=False)]
    keep_age = np.isin(donors, np.concatenate([young, old]))
    shuffles = []
    lab_yo = lab[lab.isin(["young", "old"])]
    for _ in range(10):
        s = dict(zip(lab_yo.index, rng.permutation(lab_yo.values)))
        sy = [d for d, v in s.items() if v == "young"]
        so = [d for d, v in s.items() if v == "old"]
        sp = [(sy[i], so[j]) for i, j in zip(rng.integers(len(sy), size=len(pairs)), rng.integers(len(so), size=len(pairs)))]
        shuffles.append((s, list(dict.fromkeys(sp))))
    y = (obs.age_group.values[g].astype(str) == "old").astype(int)
    return g, donors, y, keep_age, pairs, shuffles


def pair_auc(z, y, donors, pairs):
    res = [metrics._pair_auc(z, y, donors, ~np.isin(donors, [a, b]), a, b, config.SEED) for a, b in pairs]
    return np.mean(res, axis=0)


def _regressor(probe):
    from sklearn.pipeline import make_pipeline
    if probe == "knn":
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), metrics.WeightedKNN())
    if probe == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor
        p = {k: v for k, v in metrics.hgb_params().items()}
        return make_pipeline(HistGradientBoostingRegressor(**p))
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def cv_spearman(z, age, donors, probe, n_folds=5):
    """Donor-grouped CV; each donor's mean prediction minus the training mean age (see metrics._lodo_predicted_age)."""
    w = metrics._donor_weights(donors)
    pred = {}
    for tr, te in GroupKFold(n_splits=n_folds).split(z, age, donors):
        m = metrics._fit_weighted(_regressor(probe), z[tr], age[tr], w[tr])
        p = pd.Series(m.predict(z[te])).groupby(donors[te]).mean() - np.average(age[tr], weights=w[tr])
        pred.update(p.to_dict())
    pred = pd.Series(pred)
    donor_age = pd.Series(age, index=donors).groupby(level=0).first()
    return spearmanr(pred.values, donor_age.reindex(pred.index).values).statistic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=METHODS)
    ap.add_argument("--probes", nargs="*", default=["linear", "hgb"])
    ap.add_argument("--n-shuffles-wide", type=int, default=5)
    ap.add_argument("--n-shuffles-gur", type=int, default=2)
    ap.add_argument("--n-perm", type=int, default=30)
    ap.add_argument("--no-reference", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)

    adata = ad.read_h5ad(DATA, backed=None if not args.no_reference else "r")
    obs = gur.to_person_level(adata.obs)   # Gur: 91 samples -> 53 people (src/gur.py, fixed 2026-12-05)
    keep = (obs.dataset.astype(str) != GUR).values
    wide = json.loads((config.PROCESSED_DIR / "donor_splits.json").read_text())["leave_one_dataset_out"]
    groups = metrics.eligible_groups(obs[keep], wide)
    g, donors, y, keep_age, pairs, shuffles = gur_design(obs)
    gur_ct = metrics.eligible_groups(obs, [GUR])[metrics.LABEL_KEY].astype(str).tolist()
    in_ct = obs.cell_type.astype(str).values[g]
    age_g = obs.age_used.astype(float).values[g]
    reg_mask = np.isin(in_ct, gur_ct) & (age_g >= config.ADULT_MIN) & np.isfinite(age_g)
    perm_rng = np.random.default_rng(config.SEED)
    donor_age = pd.Series(age_g[reg_mask], index=donors[reg_mask]).groupby(level=0).first()
    perms = [dict(zip(donor_age.index, perm_rng.permutation(donor_age.values))) for _ in range(args.n_perm)]

    embs = {}
    for m in args.methods:
        f = EMB / f"{m}.npy"
        if not f.exists():
            print("missing, skipped:", m, flush=True)
            continue
        embs[m] = pd.DataFrame(np.load(f), index=np.load(EMB / f"{m}.obs_names.npy")).reindex(obs.index).values
    if not args.no_reference:   # Gur alone, PCA 50 (only Gur rows are used below)
        zr, names = metrics.reference_embeddings(adata, [GUR], n_pcs=50)[GUR]
        z = np.full((len(obs), zr.shape[1]), np.nan, dtype=np.float32)
        z[obs.index.get_indexer(names)] = zr
        embs["reference_gur_pca50"] = z
    del adata

    done = set()
    if out.exists():
        prev = pd.read_csv(out)
        done = set(zip(prev.method, prev.probe))
    for name, z in embs.items():
        for probe in args.probes:
            if (name, probe) in done:
                continue
            metrics.set_probe(probe)
            t = time.time()
            row = dict(method=name, probe=probe)
            if name != "reference_gur_pca50":
                zk = z[keep]
                row["wide_test_auc"] = metrics.summarize_age(
                    metrics.age_signal(obs[keep], zk, groups, scheme="test_donors"))["mean"]
                row["wide_test_auc_shuffled"] = metrics.summarize_age(metrics.age_signal(
                    obs[keep], zk, groups, scheme="test_donors", shuffle=True, n_shuffles=args.n_shuffles_wide))["mean"]
            zz, yy, dd = z[g][keep_age], y[keep_age], donors[keep_age]
            row["gur_cell_auc"], row["gur_donor_auc"] = pair_auc(zz, yy, dd, pairs)
            row["gur_cell_auc_shuffled"] = np.mean([
                pair_auc(zz, np.array([1 if s[d] == "old" else 0 for d in dd]), dd, sp)[0]
                for s, sp in shuffles[:args.n_shuffles_gur]])
            zr_, dr_ = z[g][reg_mask], donors[reg_mask]
            obs_r = cv_spearman(zr_, age_g[reg_mask], dr_, probe)
            null = np.array([cv_spearman(zr_, pd.Series(dr_).map(p).values, dr_, probe) for p in perms])
            row.update(gur_spearman_cv=obs_r, gur_spearman_null_mean=null.mean(),
                       gur_spearman_p=((null >= obs_r - 1e-12).sum() + 1) / (len(null) + 1),
                       seconds=round(time.time() - t))
            pd.DataFrame([row]).reindex(columns=COLUMNS).to_csv(out, mode="a", header=not out.exists(), index=False)
            print(time.strftime("%H:%M:%S"), json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                                         for k, v in row.items()}), flush=True)


if __name__ == "__main__":
    main()
