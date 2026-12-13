"""Person-level confidence intervals for the main Gur score (women-only donor AUC), 2026-12-08.

Why: comparing 10 vs 10 training seeds only measures training noise; the 53 people are the same in every run. With
17 young and 7 old women, the uncertainty that matters is "would this hold for other people?". This script answers it
by resampling PEOPLE (bootstrap), and for method families also resampling seeds.

| Step | How |
|---|---|
| 1 Pair outcomes | for every embedding and probe (linear, kNN): the 17 x 7 matrix of women-only pair outcomes, exactly as scripts/gur_women_eval.py (probe trained on every other young / old person; 1 = old woman scored higher). Cached in results/tables/gur_pairs[_<variant>]/ |
| 2 Method CI | 4,000 bootstraps: resample the 17 young and the 7 old women with replacement (separately); AUC = mean of the resampled pair matrix. Percentile 95 % CI |
| 3 Family CI | family = the seeds of one method (e.g. scVI seeds 0-9). Each bootstrap resamples people AND seeds; family AUC = mean over the resampled seeds |
| 4 Differences | the same bootstrap draw of people for both families (paired over people), seeds resampled in each; 95 % CI of the difference and the share of draws <= 0 (one-sided bootstrap p) |
Note: the probes are not retrained per bootstrap (outcomes of the held-out pairs are fixed), so the CI covers the
sampling of test people, not the variability of the training set; it is the standard leave-pair-out bootstrap.
Output: results/tables/gur_person_ci[_<variant>].csv (methods and families) and gur_person_ci_diff[_<variant>].csv.
Usage: python scripts/gur_person_ci.py [--n-boot 4000]
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config, gur, metrics  # noqa: E402

GUR = "Gur_2022_external"
DATA, EMB = config.GUR_DATA, config.GUR_EMB
SUF = f"_{config.GUR_VARIANT}" if config.GUR_VARIANT else ""
CACHE = config.TABLE_DIR / f"gur_pairs{SUF}"

# family name -> regex over method names (one entry per seed). Order = report order.
FAMILIES = {
    "Gur alone (reference)": r"reference_gur_pca50",
    "Gur alone, 10 PCs (same size as integrated)": r"reference_gur_pca10",
    "No integration (PCA)": r"unintegrated_pca_d10",
    "Harmony": r"harmony_d10_s[0-2]",
    "CellANOVA": r"cellanova_d10",
    "scCobra": r"sccobra_s[0-2]",
    "scVI": r"scvi_seed[0-9]",
    "scVI, Gur projected (true external)": r"scvi_refmap_s[0-2]",
    "scVI-Age lambda 0": r"scvi_age_la0_ad0(_s[12])?",
    "scVI-Age v2": r"scvi_age2_la10_ad0(_s[1-9])?",
    "scVI-Age v2, shuffled ages": r"scvi_age2_la10_ad0_shuffled(_s[12])?",
    "scVI-Age v3": r"scvi_age3_la10_ad0(_s[12])?",
    "scVI-Age v3, shuffled ages": r"scvi_age3_la10_ad0_shuffled(_s[12])?",
    "scVI-Age v3b": r"scvi_age3b_la10_ad0(_s[12])?",
    "scVI-Age v3b, shuffled ages": r"scvi_age3b_la10_ad0_shuffled(_s[12])?",
    "scVI-Age v2m": r"scvi_age2m_la10_ad0(_s[12])?",
    "scVI-Age v2m, shuffled ages": r"scvi_age2m_la10_ad0_shuffled(_s[12])?",
    "scVI-Age v4": r"scvi_age4_la10_ad0(_s[12])?",
    "scVI-Age v4g": r"scvi_age4g_la10_ad0(_s[12])?",
    "Geneformer (zero-shot, 10 PCs)": r"geneformer_d10",
    "Geneformer (zero-shot, full 768-d)": r"geneformer_d768",
    "scVI, age-mix reweighted": r"scvi_reweight_s[0-2]",
    "scVI, resampled (equal weights)": r"scvi_resample_s[0-2]",
    "scVI-BulkAge (exploratory)": r"scvi_bulkage_all(_s[12])?",
    "scVI-BulkAge, no Gur targets": r"scvi_bulkage_nogur(_s[12])?",
    "scVI-BulkAge, shuffled GTEx ages": r"scvi_bulkage_shuf(_s[12])?",
    "MrVI z, sample-aware (exploratory)": r"mrvi_z(_s[12])?",
    "MrVI u, sample-blind": r"mrvi_u(_s[12])?",
    "scCross (integration, 10 PCs)": r"sccross_int_d10(_s[12])?",
    "scCross (integration, 50-d)": r"sccross_int_d50(_s[12])?",
}
COMPARISONS = [("scVI-Age v2", "scVI"), ("scVI", "Gur alone (reference)"),
               ("scVI", "Gur alone, 10 PCs (same size as integrated)"),
               ("scVI, Gur projected (true external)", "scVI"),
               ("scVI, Gur projected (true external)", "Gur alone (reference)"),
               ("scVI, Gur projected (true external)", "Gur alone, 10 PCs (same size as integrated)"),
               ("scVI-Age v2", "Gur alone, 10 PCs (same size as integrated)"), ("scVI-Age v2", "Gur alone (reference)"),
               ("scVI-Age v2", "scVI-Age v2, shuffled ages"), ("scVI-Age v2", "scVI-Age lambda 0"),
               ("scVI-Age lambda 0", "scVI"), ("scVI-Age v3", "scVI"), ("scVI-Age v3", "scVI-Age v2"),
               ("scVI-Age v3", "scVI-Age v3, shuffled ages"), ("scVI-Age v3b", "scVI"),
               ("scVI-Age v2m", "scVI"), ("scVI-Age v2m", "scVI-Age v2m, shuffled ages"),
               ("scVI-Age v4", "scVI"), ("scVI-Age v4g", "scVI"),
               ("Geneformer (zero-shot, 10 PCs)", "scVI"),
               ("Geneformer (zero-shot, 10 PCs)", "Gur alone, 10 PCs (same size as integrated)"),
               ("Geneformer (zero-shot, full 768-d)", "scVI"),
               ("scVI, age-mix reweighted", "scVI"),
               ("scVI, age-mix reweighted", "scVI, resampled (equal weights)"),
               ("scVI, resampled (equal weights)", "scVI"),
               ("Geneformer (zero-shot, full 768-d)", "Gur alone (reference)"),
               ("scVI-BulkAge (exploratory)", "scVI"), ("scVI-BulkAge (exploratory)", "scVI-BulkAge, shuffled GTEx ages"),
               ("scVI-BulkAge, no Gur targets", "scVI"), ("scVI-BulkAge (exploratory)", "scVI-Age v2"),
               ("MrVI z, sample-aware (exploratory)", "scVI"), ("MrVI u, sample-blind", "scVI"),
               ("MrVI z, sample-aware (exploratory)", "MrVI u, sample-blind"),
               ("scCross (integration, 10 PCs)", "scVI"), ("scCross (integration, 50-d)", "scVI"),
               ("scVI", "Harmony"), ("scVI", "scCobra"), ("scVI", "No integration (PCA)"), ("scVI", "CellANOVA")]


def pair_matrices(names, probes):
    adata = ad.read_h5ad(DATA)
    obs = gur.to_person_level(adata.obs)
    g = obs.dataset.astype(str).values == GUR
    lab = obs[g].drop_duplicates("donor_key").set_index("donor_key")
    grp, sex = lab.age_group.astype(str), lab.sex.astype(str)
    old = np.sort(grp.index[grp == "old"].values)
    young_w = np.sort(grp.index[(grp == "young") & (sex == "female")].values)
    assert (sex[old] == "female").all()
    yo = grp.index[grp.isin(["young", "old"])].values
    CACHE.mkdir(exist_ok=True)
    embs = {}
    for m in names:
        f = EMB / f"{m}.npy"
        if f.exists():
            embs[m] = (pd.DataFrame(np.load(f), index=np.load(EMB / f"{m}.obs_names.npy")).reindex(obs.index).values,
                       obs)
    for npc in (50, 10):   # 10 PCs: same dimension as every integrated embedding (fair for kNN)
        zr, rn = metrics.reference_embeddings(adata, [GUR], n_pcs=npc)[GUR]
        embs[f"reference_gur_pca{npc}"] = (zr, obs.loc[rn])
    out = {}
    for m, (z_all, o_all) in embs.items():
        is_g = o_all.dataset.astype(str).values == GUR
        d_all = o_all.donor_key.values[is_g].astype(str)
        k = np.isin(d_all, yo)
        zz, dd = z_all[is_g][k], d_all[k]
        y = np.isin(dd, old).astype(int)
        for probe in probes:
            f = CACHE / f"{m}__{probe}.npy"
            if not f.exists():
                metrics.set_probe(probe)
                M = np.array([[metrics._pair_auc(zz, y, dd, ~np.isin(dd, [a, b]), a, b, config.SEED)[1] for b in old]
                              for a in young_w])
                metrics.set_probe("linear")
                np.save(f, M)
                print(f"  pairs {m} {probe}: AUC {M.mean():.3f}", flush=True)
            out[(m, probe)] = np.load(f)
    return out, len(young_w), len(old)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--probes", nargs="*", default=["linear", "knn"])
    args = ap.parse_args()
    names = sorted(f.name[:-4] for f in EMB.glob("*.npy") if not f.name.endswith(".obs_names.npy")
                   and "smoke" not in f.name)
    names = [n for n in names if any(re.fullmatch(r, n) for r in FAMILIES.values())]
    mats, ny, no = pair_matrices(names, args.probes)
    rng = np.random.default_rng(config.SEED)
    iy = rng.integers(ny, size=(args.n_boot, ny))
    io = rng.integers(no, size=(args.n_boot, no))

    def boot(M):   # AUC per bootstrap draw of people
        return np.array([M[np.ix_(a, b)].mean() for a, b in zip(iy, io)])

    rows, fam_draws = [], {}
    for probe in args.probes:
        per_method = {m: boot(M) for (m, p), M in mats.items() if p == probe}
        for fam, rx in FAMILIES.items():
            members = sorted(m for m in per_method if re.fullmatch(rx, m))
            if not members:
                continue
            obs_aucs = np.array([mats[(m, probe)].mean() for m in members])
            B = np.stack([per_method[m] for m in members])              # seeds x draws
            pick = rng.integers(len(members), size=(args.n_boot, len(members)))
            fam_b = B[pick, np.arange(args.n_boot)[:, None]].mean(1)     # resample seeds within each draw
            fam_draws[(fam, probe)] = fam_b
            rows.append(dict(family=fam, probe=probe, n_seeds=len(members), auc_women=obs_aucs.mean(),
                             seed_sd=obs_aucs.std(ddof=1) if len(members) > 1 else np.nan,
                             ci_low=np.percentile(fam_b, 2.5), ci_high=np.percentile(fam_b, 97.5),
                             people_only_ci_low=np.percentile(B.mean(0), 2.5),
                             people_only_ci_high=np.percentile(B.mean(0), 97.5)))
    tab = pd.DataFrame(rows)
    diffs = []
    for probe in args.probes:
        for a, b in COMPARISONS:
            if (a, probe) in fam_draws and (b, probe) in fam_draws:
                d = fam_draws[(a, probe)] - fam_draws[(b, probe)]
                ta = tab[(tab.family == a) & (tab.probe == probe)].auc_women.iloc[0]
                tb = tab[(tab.family == b) & (tab.probe == probe)].auc_women.iloc[0]
                diffs.append(dict(comparison=f"{a} - {b}", probe=probe, diff=ta - tb,
                                  ci_low=np.percentile(d, 2.5), ci_high=np.percentile(d, 97.5),
                                  p_le_0=float((d <= 0).mean())))
    dtab = pd.DataFrame(diffs)
    tab.to_csv(config.TABLE_DIR / f"gur_person_ci{SUF}.csv", index=False)
    dtab.to_csv(config.TABLE_DIR / f"gur_person_ci_diff{SUF}.csv", index=False)
    pd.set_option("display.width", 200)
    print(tab.round(3).to_string(index=False))
    print(dtab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
