"""GTEx skin as a large ground truth: power of a Gur-sized age test, and a sex-leak check (2026-12-08).

Gur has 7 old people (all women) vs 23 young (17 women, 6 men). GTEx bulk skin has hundreds of people of both sexes,
so it can tell (i) what young/old AUC a cohort of Gur's size can reach and how variable it is, (ii) how many old people
a reliable test needs, (iii) how much a Gur-like sex mix inflates the score, and (iv) whether Gur's gene-level "age"
effect looks more like GTEx age or GTEx sex.

| Part | How |
|---|---|
| Data | GTEx v8 gene reads, skin sun-exposed (lower leg) and not sun-exposed (suprapubic); genes with CPM >= 1 in >= 20 % of samples; log2(CPM + 1). Young = 20-39, old = 60-79 (decade bins) |
| effects | per gene OLS: logCPM ~ age (bin midpoint) + sex + death type (DTHHRDY, categorical) + ischemic time + RIN; t of age and of sex |
| power | technical covariates (death type, ischemic time, RIN; NOT age or sex) regressed out; 5,000 most variable genes, standardised; PCA 50 over all samples (no labels). For each design, `--reps` random cohorts; leave-pair-out donor AUC exactly as on Gur (logistic probe, balanced weights, trained on every other person of the cohort, <= 120 random pairs); null = same cohorts with old labels permuted among the women; power = share of cohorts whose AUC beats the 95th percentile of the null |
| sexleak | Gur person-level pseudobulk (all genes, atlas raw counts): age t (a) all 53 people, age only, (b) + sex, (c) women only; Spearman with GTEx age t and sex t, and partial Spearman with GTEx sex given GTEx age |
Caveats: bulk skin, not fibroblasts; GTEx donors are post-mortem; ages are 10-year bins.
Outputs: results/tables/gtex_gene_effects_v2.csv, gtex_power.csv, gtex_sexleak.csv
Usage: python scripts/gtex_power.py [effects power sexleak] [--reps 300]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from src import config  # noqa: E402

GT = Path.home() / "bmde521_data" / "external" / "gtex"
TISSUES = {"sun-exposed (lower leg)": ("gene_reads_2017-06-05_v8_skin_sun_exposed_lower_leg.gct.gz",
                                       "Skin - Sun Exposed (Lower leg)"),
           "not sun-exposed (suprapubic)": ("gene_reads_2017-06-05_v8_skin_not_sun_exposed_suprapubic.gct.gz",
                                            "Skin - Not Sun Exposed (Suprapubic)"),
           # added 2026-12-08 (stage-2 feasibility): same cell type as Gur, ~500 people; effects + sexleak only
           "cultured fibroblasts": ("gene_reads_2017-06-05_v8_cells_cultured_fibroblasts.gct.gz",
                                    "Cells - Cultured fibroblasts")}
POWER_TISSUES = ["sun-exposed (lower leg)", "not sun-exposed (suprapubic)"]
DESIGNS = [  # (name, young women, old women, young men)
    ("Gur design: 17 young women vs 7 old women", 17, 7, 0),
    ("Gur mix: + 6 young men (as Gur, all old are women)", 17, 7, 6),
    ("17 young vs 3 old", 17, 3, 0), ("17 young vs 5 old", 17, 5, 0), ("17 young vs 10 old", 17, 10, 0),
    ("17 young vs 15 old", 17, 15, 0), ("17 young vs 20 old", 17, 20, 0), ("17 young vs 30 old", 17, 30, 0),
    ("5 vs 5", 5, 5, 0), ("10 vs 10", 10, 10, 0), ("15 vs 15", 15, 15, 0), ("25 vs 25", 25, 25, 0),
]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load(tissue):
    fn, smtsd = TISSUES[tissue]
    X = pd.read_csv(GT / fn, sep="\t", skiprows=2, index_col=0).drop(columns=["Name"])
    X = X.groupby("Description").sum()
    attr = pd.read_csv(GT / "GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt", sep="\t", low_memory=False,
                       usecols=["SAMPID", "SMTSD", "SMRIN", "SMTSISCH"]).set_index("SAMPID")
    ph = pd.read_csv(GT / "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt", sep="\t").set_index("SUBJID")
    cols = [c for c in X.columns if c in attr.index and attr.loc[c, "SMTSD"] == smtsd]
    X = X[cols]
    meta = attr.loc[cols, ["SMRIN", "SMTSISCH"]].copy()
    meta["subject"] = ["-".join(c.split("-")[:2]) for c in cols]
    meta = meta.join(ph, on="subject")
    meta["age_mid"] = meta.AGE.str[:2].astype(float) + 4.5
    meta["female"] = (meta.SEX == 2).astype(float)
    meta["dth"] = meta.DTHHRDY.fillna(-1).astype(int).astype(str)
    meta = meta.fillna({"SMRIN": meta.SMRIN.median(), "SMTSISCH": meta.SMTSISCH.median()})
    cpm = X / X.sum(0) * 1e6
    keep = (cpm >= 1).mean(1) >= 0.2
    L = np.log2(cpm[keep] + 1).T   # samples x genes
    log(f"{tissue}: {L.shape[0]} samples, {L.shape[1]} genes")
    return L, meta


def tech_design(meta):
    D = pd.get_dummies(meta.dth, prefix="dth", drop_first=True).astype(float)
    D["isch"] = (meta.SMTSISCH - meta.SMTSISCH.mean()) / meta.SMTSISCH.std()
    D["rin"] = (meta.SMRIN - meta.SMRIN.mean()) / meta.SMRIN.std()
    D.insert(0, "const", 1.0)
    return D


def ols_t(Y, D, cols):
    Dm = D.values
    beta, *_ = np.linalg.lstsq(Dm, Y, rcond=None)
    res = Y - Dm @ beta
    dof = Dm.shape[0] - Dm.shape[1]
    s2 = (res ** 2).sum(0) / dof
    inv = np.linalg.pinv(Dm.T @ Dm)
    return {c: beta[D.columns.get_loc(c)] / np.sqrt(s2 * inv[D.columns.get_loc(c), D.columns.get_loc(c)])
            for c in cols}


def effects():
    out = {}
    for tissue in TISSUES:
        L, meta = load(tissue)
        D = tech_design(meta)
        D["age"] = (meta.age_mid - meta.age_mid.mean()) / meta.age_mid.std()
        D["female"] = meta.female
        t = ols_t(L.values, D, ["age", "female"])
        out[(tissue, "t_age")] = pd.Series(t["age"], index=L.columns)
        out[(tissue, "t_female")] = pd.Series(t["female"], index=L.columns)
    tab = pd.DataFrame(out)
    tab.columns = [f"{a} | {b}" for a, b in tab.columns]
    tab.to_csv(config.TABLE_DIR / "gtex_gene_effects_v2.csv")
    log("effects written", tab.shape)
    return tab


def lpo_auc(Z, y, rng, max_pairs=120):
    young, old = np.where(y == 0)[0], np.where(y == 1)[0]
    pairs = [(a, b) for a in young for b in old]
    if len(pairs) > max_pairs:
        pairs = [pairs[i] for i in rng.choice(len(pairs), max_pairs, replace=False)]
    hits = []
    for a, b in pairs:
        tr = np.ones(len(y), bool)
        tr[[a, b]] = False
        clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=500).fit(Z[tr], y[tr])
        p = clf.predict_proba(Z[[a, b]])[:, 1]
        hits.append(float(p[1] > p[0]))
    return float(np.mean(hits))


def power(reps):
    rows = []
    for tissue in POWER_TISSUES:
        L, meta = load(tissue)
        R = L.values - tech_design(meta).values @ np.linalg.lstsq(tech_design(meta).values, L.values, rcond=None)[0]
        top = np.argsort(-R.var(0))[:5000]
        R = R[:, top]
        R = (R - R.mean(0)) / R.std(0)
        u, s, _ = np.linalg.svd(R, full_matrices=False)
        Z = u[:, :50] * s[:50]
        Z = Z / Z.std(0)
        yw = np.where((meta.female == 1) & (meta.age_mid < 40))[0]
        ow = np.where((meta.female == 1) & (meta.age_mid >= 60))[0]
        ym = np.where((meta.female == 0) & (meta.age_mid < 40))[0]
        rng = np.random.default_rng(config.SEED)
        for name, ny, no, nm in DESIGNS:
            if ny > len(yw) or no > len(ow) or nm > len(ym):
                log(f"skip {name}: not enough people")
                continue
            real, null = [], []
            for _ in range(reps):
                iy, io, im = (rng.choice(yw, ny, replace=False), rng.choice(ow, no, replace=False),
                              rng.choice(ym, nm, replace=False))
                idx = np.concatenate([iy, io, im])
                y = np.r_[np.zeros(ny), np.ones(no), np.zeros(nm)].astype(int)
                real.append(lpo_auc(Z[idx], y, rng))
                ys = y.copy()
                women = np.arange(ny + no)
                ys[women] = rng.permutation(y[women])   # permute among women only; men stay young
                null.append(lpo_auc(Z[idx], ys, rng))
            real, null = np.array(real), np.array(null)
            thr = np.percentile(null, 95)
            rows.append(dict(tissue=tissue, design=name, young_women=ny, old_women=no, young_men=nm,
                             auc_mean=real.mean(), auc_p2_5=np.percentile(real, 2.5),
                             auc_p97_5=np.percentile(real, 97.5), null_mean=null.mean(), null_p95=thr,
                             power=float((real > thr).mean())))
            log(tissue, name, {k: round(v, 3) for k, v in rows[-1].items() if isinstance(v, float)})
            pd.DataFrame(rows).to_csv(config.TABLE_DIR / "gtex_power.csv", index=False)
    return pd.DataFrame(rows)


def sexleak():
    import anndata as ad
    import scipy.sparse as sp
    from scipy.stats import spearmanr
    from src import gur
    eff = pd.read_csv(config.TABLE_DIR / "gtex_gene_effects_v2.csv", index_col=0)
    comb = ad.read_h5ad(config.PROCESSED_DIR / "combined_hvg_gur.h5ad", backed="r")
    o = gur.to_person_level(comb.obs)
    o = o[o.dataset.astype(str) == "Gur_2022_external"]
    atlas = ad.read_h5ad(Path.home() / "bmde521_data/external/steele/human_dermal_fibroblast_atlas.h5ad")
    raw = atlas.raw.to_adata()
    raw = raw[pd.Index(o.index.str.removeprefix("gur_"))]
    sym = pd.Series(raw.var_names).map(atlas.var["feature_name"].astype(str)).fillna(pd.Series(raw.var_names)).values
    codes, people = pd.factorize(o.donor_key.astype(str).values)
    M = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))))
    pb = pd.DataFrame(np.asarray((M @ sp.csr_matrix(raw.X)).todense()), index=people, columns=sym)
    pb = pb.T.groupby(level=0).sum().T
    cpm = pb.div(pb.sum(1), axis=0) * 1e6
    pb = np.log2(cpm.loc[:, (cpm >= 1).mean(0) >= 0.2] + 1)
    per = o.drop_duplicates("donor_key").set_index("donor_key").reindex(people)
    age = per.age_used.astype(float)
    fem = (per.sex.astype(str) == "female").astype(float)
    ok = age >= config.ADULT_MIN
    rows = []

    def tvals(mask, with_sex):
        D = pd.DataFrame({"const": 1.0, "age": (age - age.mean()) / age.std()}, index=people)[mask]
        if with_sex:
            D["female"] = fem[mask]
        return pd.Series(ols_t(pb[mask].values, D, ["age"])["age"], index=pb.columns)

    def sex_t(mask):   # positive control: Gur's own SEX effect should match GTEx's sex effect if bulk ~ fibroblasts
        D = pd.DataFrame({"const": 1.0, "female": fem, "age": (age - age.mean()) / age.std()}, index=people)[mask]
        return pd.Series(ols_t(pb[mask].values, D, ["female"])["female"], index=pb.columns)

    variants = {"POSITIVE CONTROL: Gur sex effect (age + sex)": sex_t(ok.values),
                "all 53, age only": tvals(ok.values, False), "all 53, age + sex": tvals(ok.values, True),
                "women only, age": tvals((ok & (fem == 1)).values, False)}
    for tissue in TISSUES:
        ta, ts = eff[f"{tissue} | t_age"], eff[f"{tissue} | t_female"]
        for v, tg in variants.items():
            g = tg.index.intersection(ta.dropna().index)
            r_age = spearmanr(tg[g], ta[g]).statistic
            r_sex = spearmanr(tg[g], ts[g]).statistic
            r_as = spearmanr(ta[g], ts[g]).statistic
            partial = (r_sex - r_age * r_as) / np.sqrt((1 - r_age ** 2) * (1 - r_as ** 2))
            rows.append(dict(tissue=tissue, gur_variant=v, n_genes=len(g), rho_gtex_age=r_age,
                             rho_gtex_female=r_sex, partial_rho_female_given_age=partial))
    tab = pd.DataFrame(rows)
    tab.to_csv(config.TABLE_DIR / "gtex_sexleak.csv", index=False)
    print(tab.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*", default=["effects", "sexleak", "power"])
    ap.add_argument("--reps", type=int, default=300)
    args = ap.parse_args()
    if "effects" in args.parts:
        effects()
    if "sexleak" in args.parts:
        sexleak()
    if "power" in args.parts:
        tab = power(args.reps)
        pd.set_option("display.width", 220)
        print(tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
