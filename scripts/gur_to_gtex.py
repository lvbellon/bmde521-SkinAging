"""Amendment 12 (pre-registered 2026-12-09): train an age signature on Gur women, test it on GTEx bulk.

Training: Gur women, 17 young (<40) vs 7 old (60+), person pseudobulk log CPM (genes with CPM >= 1 in >= 20 % of the
53 people, as Amendment 10), intersected with GTEx genes. Each gene z-scored within its cohort (Gur: over the 24
women; GTEx: over all women of that tissue).
Primary: the 100 genes with largest |Hedges' g| (old vs young) in Gur; score = mean z(up) - mean z(down);
AUC for GTEx sun-exposed skin women 60-79 vs 20-39; 95 % CI from 4,000 bootstraps over GTEx people;
null: 1,000 shuffles of the 24 Gur women's labels (signature re-selected), p = (1 + #{AUC_null >= AUC}) / 1001.
Claim: CI excludes 0.5 and p < 0.05.
Secondary (no claim): k = 20 and 500; L2 logistic regression on all genes (C = 1); GTEx men; not-sun-exposed skin;
cultured fibroblasts; Spearman of the score with age (bin midpoint) over all women of the tissue.
Run: ~/.venvs/skin-main/bin/python scripts/gur_to_gtex.py      Output: results/tables/gur_to_gtex.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src import config  # noqa: E402

DATA = Path.home() / "bmde521_data"
GT = DATA / "external" / "gtex"
TISSUE = {"skin_sun": "skin_sun_exposed_lower_leg", "skin_nosun": "skin_not_sun_exposed_suprapubic",
          "fibro": "cells_cultured_fibroblasts"}
N_NULL, N_BOOT = 1000, 4000


def gur():
    a = ad.read_h5ad(DATA / "processed" / "combined_full_gur.h5ad", backed="r")
    m = (a.obs.dataset.astype(str) == "Gur_2022_external").values
    g = a[m].to_memory()
    person = pd.read_csv(DATA / "processed" / "gur_sample_person.csv").set_index("sample").person
    g.obs["person"] = g.obs.donor_id.astype(str).map(person).values
    lab = g.obs.groupby("person", observed=True).agg(sex=("sex", "first"), grp=("age_group", "first"))
    X = g.X.tocsr() if sp.issparse(g.X) else sp.csr_matrix(g.X)
    P = pd.get_dummies(g.obs.person).astype(float)
    pb = pd.DataFrame(np.asarray((sp.csr_matrix(P.values.T) @ X).todense()), index=P.columns, columns=g.var_names)
    cpm = pb.div(pb.sum(axis=1), axis=0) * 1e6
    keep = (cpm >= 1).mean() >= 0.2
    L = np.log1p(cpm.loc[:, keep])
    lab = lab.loc[L.index]
    w = lab.sex.astype(str).eq("female") & lab.grp.astype(str).isin(["young", "old"])
    return L[w.values], (lab.grp[w] == "old").astype(int).values


def gtex(tissue):
    X = pd.read_csv(GT / f"gene_reads_2017-06-05_v8_{TISSUE[tissue]}.gct.gz", sep="\t", skiprows=2)
    X = X.drop(columns=["id", "Name"]).groupby("Description").sum().T
    subj = X.index.str.split("-").str[:2].str.join("-")
    X = X[~pd.Index(subj).duplicated()]
    subj = X.index.str.split("-").str[:2].str.join("-")
    L = np.log1p(X.div(X.sum(axis=1), axis=0) * 1e6)
    ph = pd.read_csv(GT / "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt", sep="\t").set_index("SUBJID")
    meta = pd.DataFrame({"sex": ph.loc[subj, "SEX"].values,
                         "age": ph.loc[subj, "AGE"].str[:2].astype(float).values + 4.5}, index=L.index)
    return L, meta


def z(L):
    s = L.std(axis=0).replace(0, 1)
    return (L - L.mean(axis=0)) / s


def hedges(Z, y):
    a, b = Z[y == 1], Z[y == 0]
    n1, n0 = len(a), len(b)
    sp_ = np.sqrt(((n1 - 1) * a.var(0, ddof=1) + (n0 - 1) * b.var(0, ddof=1)) / (n1 + n0 - 2))
    g = (a.mean(0) - b.mean(0)) / np.where(sp_ == 0, np.inf, sp_)
    return g * (1 - 3 / (4 * (n1 + n0) - 9))


def signature_score(gz, Zt, k):
    idx = np.argsort(-np.abs(gz))[:k]
    up, dn = idx[gz[idx] > 0], idx[gz[idx] < 0]
    s = np.zeros(len(Zt))
    if len(up):
        s += Zt[:, up].mean(1)
    if len(dn):
        s -= Zt[:, dn].mean(1)
    return s


def boot_ci(score, y, rng):
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    v = [roc_auc_score(np.r_[np.ones(len(i1)), np.zeros(len(i0))],
                       np.r_[score[rng.choice(i1, len(i1))], score[rng.choice(i0, len(i0))]]) for _ in range(N_BOOT)]
    return np.percentile(v, [2.5, 97.5])


def main():
    rng = np.random.default_rng(0)
    Lg, yg = gur()
    print("Gur women", len(yg), "old", yg.sum(), "genes", Lg.shape[1], flush=True)
    rows = []
    for tissue in ("skin_sun", "skin_nosun", "fibro"):
        Lt, meta = gtex(tissue)
        genes = [c for c in Lg.columns if c in Lt.columns]
        Zg = z(Lg[genes]).values
        for sex, sname in ((2, "women"), (1, "men")):
            if tissue != "skin_sun" and sex == 1:
                continue
            ms = (meta.sex == sex).values
            Zt_all = z(Lt.loc[ms, genes]).values
            age = meta.age.values[ms]
            sel = (age < 40) | (age >= 60)
            Zt, yt = Zt_all[sel], (age[sel] >= 60).astype(int)
            gz = hedges(Zg, yg)
            for k in (100, 20, 500):
                s = signature_score(gz, Zt, k)
                auc = roc_auc_score(yt, s)
                lo, hi = boot_ci(s, yt, rng)
                rho = spearmanr(signature_score(gz, Zt_all, k), age).correlation
                row = {"tissue": tissue, "test_sex": sname, "model": f"signature_k{k}", "n_young": int((yt == 0).sum()),
                       "n_old": int(yt.sum()), "n_genes": len(genes), "auc": auc, "ci_lo": lo, "ci_hi": hi,
                       "spearman_age_all": rho}
                primary = tissue == "skin_sun" and sname == "women" and k == 100
                if primary:
                    null = np.array([roc_auc_score(yt, signature_score(hedges(Zg, rng.permutation(yg)), Zt, k))
                                     for _ in range(N_NULL)])
                    row.update(p_perm=(1 + (null >= auc).sum()) / (N_NULL + 1), null_mean=null.mean(),
                               primary=True, claim=bool(lo > 0.5 and row.get("p_perm", 1) < 0.05))
                    row["claim"] = bool(lo > 0.5 and row["p_perm"] < 0.05)
                rows.append(row)
                print(row, flush=True)
            clf = LogisticRegression(C=1.0, max_iter=5000).fit(Zg, yg)
            s = clf.decision_function(Zt)
            lo, hi = boot_ci(s, yt, rng)
            rows.append({"tissue": tissue, "test_sex": sname, "model": "logreg_l2_C1", "n_young": int((yt == 0).sum()),
                         "n_old": int(yt.sum()), "n_genes": len(genes), "auc": roc_auc_score(yt, s), "ci_lo": lo,
                         "ci_hi": hi, "spearman_age_all": spearmanr(clf.decision_function(Zt_all), age).correlation})
            print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(config.TABLE_DIR / "gur_to_gtex.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
