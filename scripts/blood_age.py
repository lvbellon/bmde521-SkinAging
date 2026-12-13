"""Amendment 14 (pre-registered 2026-12-09): does integration keep donor age in blood, where old people are many?

Run: ~/.venvs/skin-main/bin/python scripts/blood_age.py embed     (embeddings)
     ~/.venvs/skin-main/bin/python scripts/blood_age.py score     (tests)
| Step | How (same settings as skin unless stated) |
|---|---|
| Cells | ~/bmde521_data/blood/blood_cd8.h5ad (scripts/blood_download.py): CD8 T cells, <= 100 per person |
| Genes | filter_genes(min_cells=3), 3,000 HVG seurat_v3 on counts, batch = dataset |
| Methods | PCA (normalize 1e4, log1p, 10 PCs; src/baselines.pca recipe), Harmony on those 10 PCs (seeds 0-2), scVI (src/gpu_baselines.run_scvi, seeds 0-2), reference: OneK1K alone PCA 50 |
| Test | OneK1K people young (18-39) vs old (60+); 10-fold person CV x 5 repeats (folds stratified by sex x age group); probe (src/metrics linear / kNN, each person and age group weighted equally) trained on other folds' young + old people, both sexes; person score = mean out-of-fold probability (averaged over repeats); AUC in women and in men |
| CI | 4,000 bootstraps of people (young and old resampled separately, within sex); method families resample seeds too; differences paired over people |
| Null | 200 within-sex permutations of person labels with retraining (1 CV repeat), linear probe, seed 0 of each family |
| Secondary | Gur-sized draws: 1,000 draws of 17 young vs 7 old OneK1K women from the out-of-fold scores; Spearman of person score with age over all OneK1K people (40-59 scored out of fold too) |
Output: <data>/blood/emb/<method>.npy; results/tables/blood_age.csv, blood_age_diff.csv, blood_age_gursized.csv
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src import baselines, config, metrics  # noqa: E402
from src import gpu_baselines as gb  # noqa: E402

D = Path.home() / "bmde521_data" / "blood"
EMB = D / "emb"
EXT = "OneK1K"
FAMILIES = {"OneK1K alone (PCA 50)": ["ref_onek1k_pca50"], "No integration (PCA)": ["pca_d10"],
            "Harmony": ["harmony_s0", "harmony_s1", "harmony_s2"], "scVI": ["scvi_s0", "scvi_s1", "scvi_s2"]}
COMPARE = [("scVI", "Harmony"), ("scVI", "No integration (PCA)"), ("Harmony", "No integration (PCA)"),
           ("scVI", "OneK1K alone (PCA 50)"), ("Harmony", "OneK1K alone (PCA 50)")]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load():
    a = ad.read_h5ad(D / "blood_cd8.h5ad")
    sc.pp.filter_genes(a, min_cells=3)
    sc.pp.highly_variable_genes(a, flavor="seurat_v3", n_top_genes=3000, batch_key="dataset")
    a = a[:, a.var.highly_variable].copy()
    a.X = a.X.tocsr()
    a.obs["dataset"] = a.obs.dataset.astype("category")
    return a


def save(name, z, names):
    EMB.mkdir(parents=True, exist_ok=True)
    np.save(EMB / f"{name}.npy", np.asarray(z, dtype=np.float32))
    np.save(EMB / f"{name}.obs_names.npy", np.asarray(names, dtype=str))


def embed():
    a = load()
    log("cells", a.n_obs, "genes", a.n_vars, "people", a.obs.person.nunique())
    b = a.copy()
    sc.pp.normalize_total(b, target_sum=1e4)
    sc.pp.log1p(b)
    sc.pp.pca(b, n_comps=10, svd_solver="arpack", random_state=config.SEED)
    pcs = b.obsm["X_pca"]
    save("pca_d10", pcs, a.obs_names)
    for k in range(3):
        save(f"harmony_s{k}", baselines.harmony(np.ascontiguousarray(pcs), a.obs, seed=config.SEED + k), a.obs_names)
        log("harmony", k)
    e = b[b.obs.dataset == EXT].copy()
    sc.pp.pca(e, n_comps=50, svd_solver="arpack", random_state=config.SEED)
    save("ref_onek1k_pca50", e.obsm["X_pca"], e.obs_names)
    for k in range(3):
        t = time.time()
        z, _ = gb.run_scvi(a, seed=config.SEED + k)
        save(f"scvi_s{k}", z, a.obs_names)
        log("scvi", k, round(time.time() - t), "s")


def oof_scores(z, d, y, sex, test_people, labelled, rng, repeats=5, folds=10):
    """Out-of-fold person scores. labelled: people with a young/old label (train candidates)."""
    people = np.array(sorted(test_people))
    out = pd.DataFrame(0.0, index=people, columns=range(repeats))
    strata = pd.Series({p: f"{sex[p]}|{labelled.get(p, 'mid')}" for p in people})
    for r in range(repeats):
        fold = pd.Series(0, index=people)
        for _, idx in strata.groupby(strata).groups.items():
            idx = rng.permutation(np.array(idx))
            fold[idx] = np.arange(len(idx)) % folds
        for f in range(folds):
            te_people = fold.index[fold == f]
            tr = np.isin(d, [p for p in labelled if p not in set(te_people)])
            te = np.isin(d, te_people)
            p = metrics._fit_predict(z, y, d, tr, te, config.SEED)
            out.loc[te_people, r] = pd.Series(p).groupby(d[te]).mean().reindex(te_people).values
    return out.mean(1)


def auc_boot(s, old_set, young_set, rng, n=4000):
    o, yv = s[list(old_set)].values, s[list(young_set)].values
    obs = roc_auc_score(np.r_[np.ones(len(o)), np.zeros(len(yv))], np.r_[o, yv])
    b = np.array([roc_auc_score(np.r_[np.ones(len(o)), np.zeros(len(yv))],
                                np.r_[rng.choice(o, len(o)), rng.choice(yv, len(yv))]) for _ in range(n)])
    return obs, b


def score():
    people = pd.read_csv(D / "blood_people.csv").set_index("person")
    ext = people[people.dataset == EXT]
    sex = ext.sex.to_dict()
    grp = ext.age_group.to_dict()
    labelled = {p: g for p, g in grp.items() if g in ("young", "old")}
    sets = {s: ({p for p in labelled if labelled[p] == "old" and sex[p] == s},
                {p for p in labelled if labelled[p] == "young" and sex[p] == s}) for s in ("female", "male")}
    log({s: (len(o), len(y)) for s, (o, y) in sets.items()}, "old / young OneK1K people")
    rows, scores, rng = [], {}, np.random.default_rng(0)
    for probe in ("linear", "knn"):
        metrics.set_probe(probe)
        for fam, members in FAMILIES.items():
            for m in members:
                z = np.load(EMB / f"{m}.npy")
                names = np.load(EMB / f"{m}.obs_names.npy")
                obs = pd.DataFrame(index=names).join(
                    ad.read_h5ad(D / "blood_cd8.h5ad", backed="r").obs[["person"]])
                d = obs.person.values.astype(str)
                k = np.isin(d, ext.index)
                zz, dd = z[k], d[k]
                y = np.array([1 if labelled.get(p) == "old" else 0 for p in dd])
                s = oof_scores(zz, dd, y, sex, ext.index, labelled, np.random.default_rng(1))
                scores[(m, probe)] = s
                log(probe, m, {sx: round(auc_boot(s, *sets[sx], rng, 1)[0], 3) for sx in sets})
        metrics.set_probe("linear")
    # family AUC + CI (people and seeds resampled), per sex
    draws = {}
    for probe in ("linear", "knn"):
        for sx, (o_set, y_set) in sets.items():
            o_l, y_l = sorted(o_set), sorted(y_set)
            idx_o = rng.integers(0, len(o_l), (4000, len(o_l)))
            idx_y = rng.integers(0, len(y_l), (4000, len(y_l)))
            for fam, members in FAMILIES.items():
                vals, obs_aucs = [], []
                for m in members:
                    s = scores[(m, probe)]
                    obs_aucs.append(roc_auc_score(np.r_[np.ones(len(o_l)), np.zeros(len(y_l))],
                                                  np.r_[s[o_l].values, s[y_l].values]))
                b = np.empty(4000)
                seeds = rng.integers(0, len(members), (4000, len(members)))
                for i in range(4000):
                    a_ = []
                    for j in seeds[i]:
                        s = scores[(members[j], probe)]
                        so, sy = s[o_l].values[idx_o[i]], s[y_l].values[idx_y[i]]
                        a_.append((so[:, None] > sy[None, :]).mean() + 0.5 * (so[:, None] == sy[None, :]).mean())
                    b[i] = np.mean(a_)
                draws[(fam, probe, sx)] = b
                rows.append(dict(family=fam, probe=probe, sex=sx, n_old=len(o_l), n_young=len(y_l),
                                 n_seeds=len(members), auc=np.mean(obs_aucs), ci_lo=np.percentile(b, 2.5),
                                 ci_hi=np.percentile(b, 97.5)))
    tab = pd.DataFrame(rows)
    # null: within-sex permutations of labels, retraining, linear, seed 0 of each family
    metrics.set_probe("linear")
    for fam, members in FAMILIES.items():
        m = members[0]
        z = np.load(EMB / f"{m}.npy")
        names = np.load(EMB / f"{m}.obs_names.npy")
        obs = pd.DataFrame(index=names).join(ad.read_h5ad(D / "blood_cd8.h5ad", backed="r").obs[["person"]])
        d = obs.person.values.astype(str)
        k = np.isin(d, list(labelled))
        zz, dd = z[k], d[k]
        null = {sx: [] for sx in sets}
        prng = np.random.default_rng(2)
        for it in range(200):
            perm = {}
            for sx in ("female", "male"):
                ps = [p for p in labelled if sex[p] == sx]
                perm.update(dict(zip(ps, prng.permutation([labelled[p] for p in ps]))))
            y = np.array([1 if perm[p] == "old" else 0 for p in dd])
            s = oof_scores(zz, dd, y, sex, list(labelled), perm, prng, repeats=1)
            for sx in sets:
                o_l = [p for p in perm if perm[p] == "old" and sex[p] == sx]
                y_l = [p for p in perm if perm[p] == "young" and sex[p] == sx]
                null[sx].append(roc_auc_score(np.r_[np.ones(len(o_l)), np.zeros(len(y_l))],
                                              np.r_[s[o_l].values, s[y_l].values]))
            if it % 50 == 0:
                log("null", fam, it)
        for sx in sets:
            r = (tab.family == fam) & (tab.probe == "linear") & (tab.sex == sx)
            nl = np.array(null[sx])
            tab.loc[r, "null_mean"] = nl.mean()
            tab.loc[r, "p"] = (1 + (nl >= tab.loc[r, "auc"].iloc[0]).sum()) / (1 + len(nl))
    tab["claim_age_kept"] = (tab.ci_lo > 0.5) & (tab.p < 0.05)
    diffs = []
    for probe in ("linear", "knn"):
        for sx in sets:
            for a_, b_ in COMPARE:
                dlt = draws[(a_, probe, sx)] - draws[(b_, probe, sx)]
                ta = tab[(tab.family == a_) & (tab.probe == probe) & (tab.sex == sx)].auc.iloc[0]
                tb = tab[(tab.family == b_) & (tab.probe == probe) & (tab.sex == sx)].auc.iloc[0]
                diffs.append(dict(comparison=f"{a_} - {b_}", probe=probe, sex=sx, diff=ta - tb,
                                  ci_lo=np.percentile(dlt, 2.5), ci_hi=np.percentile(dlt, 97.5),
                                  differs=bool(np.percentile(dlt, 2.5) > 0 or np.percentile(dlt, 97.5) < 0)))
    # Gur-sized draws and Spearman with age (linear, seed 0)
    gs = []
    o_l, y_l = sorted(sets["female"][0]), sorted(sets["female"][1])
    for fam, members in FAMILIES.items():
        s = scores[(members[0], "linear")]
        v = []
        for _ in range(1000):
            oo, yy = rng.choice(o_l, 7, replace=False), rng.choice(y_l, 17, replace=False)
            v.append(roc_auc_score(np.r_[np.ones(7), np.zeros(17)], np.r_[s[oo].values, s[yy].values]))
        ages = ext.age.reindex(s.index)
        gs.append(dict(family=fam, gur_sized_median=np.median(v), gur_sized_lo=np.percentile(v, 2.5),
                       gur_sized_hi=np.percentile(v, 97.5), share_below_0_6=float(np.mean(np.array(v) < 0.6)),
                       spearman_age_all=spearmanr(s.values, ages.values, nan_policy="omit").correlation,
                       n_people_spearman=int(ages.notna().sum())))
    T = config.TABLE_DIR
    tab.to_csv(T / "blood_age.csv", index=False)
    pd.DataFrame(diffs).to_csv(T / "blood_age_diff.csv", index=False)
    pd.DataFrame(gs).to_csv(T / "blood_age_gursized.csv", index=False)
    pd.set_option("display.width", 220)
    print(tab.round(3).to_string(index=False))
    print(pd.DataFrame(diffs).round(3).to_string(index=False))
    print(pd.DataFrame(gs).round(3).to_string(index=False))


if __name__ == "__main__":
    {"embed": embed, "score": score}[sys.argv[1]]()
