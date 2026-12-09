"""Amendment 10 (pre-registered 2026-12-09 in the outline doc): why is age weaker than sex? Measured on Gur genes.

Same rules for both traits. Age: 7 old vs 17 young women. Sex: men vs women under 60, subsampled to 7 men vs 17 women.

| Measure | Definition |
|---|---|
| max_g, n_g1, n_g2 | per gene Hedges' g on person pseudobulk (log CPM); largest |g|; genes with |g| > 1 and > 2 |
| shap_top1/10/100, cv_auc | L2 logistic regression on standardised genes, 5-fold CV; linear SHAP = coef x (x - train mean) on held-out people; share of total mean |SHAP| in the top 1 / 10 / 100 genes; CV AUC |
| person_consistency | leave one person out: top 20 genes by |g| on the others; share of (held-out person, gene) on the correct side of the training midpoint |
| cell_auc | for the top 20 genes: cell-level AUC between groups, each person weighted equally, direction of g |
| n_r2_03 | genes with R^2 of the trait (across people) > 0.3 |

Null: 200 label permutations (age among the 24 women; sex among people under 60, then the same 7 + 17 subsample).
Compute: sex observed = mean over 50 subsample draws; SHAP uses 10 CV repeats for observed values and 2 per permutation
(fewer than the doc's 20 repeats / 200 draws, to fit the time; logged in the doc).
Output: results/tables/gur_sex_vs_age_genes.csv (+ _null.csv, _topgenes.csv). Usage: python scripts/gur_sex_vs_age_genes.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from src import config  # noqa: E402

DATA = Path.home() / "bmde521_data" / "processed"
T = config.TABLE_DIR
N_OLD, N_YOUNG = 7, 17


def load():
    a = ad.read_h5ad(DATA / "combined_full_gur.h5ad", backed="r")
    m = (a.obs.dataset.astype(str) == "Gur_2022_external").values
    g = a[m].to_memory()
    person = pd.read_csv(DATA / "gur_sample_person.csv").set_index("sample").person
    g.obs["person"] = g.obs.donor_id.astype(str).map(person).values
    lab = g.obs.groupby("person", observed=True).agg(sex=("sex", "first"), grp=("age_group", "first"))
    X = g.X.tocsr() if sp.issparse(g.X) else sp.csr_matrix(g.X)
    P = pd.get_dummies(g.obs.person).astype(float)
    pb = pd.DataFrame(np.asarray((sp.csr_matrix(P.values.T) @ X).todense()), index=P.columns, columns=g.var_names)
    cpm = pb.div(pb.sum(axis=1), axis=0) * 1e6
    keep = (cpm >= 1).mean() >= 0.2
    L = np.log1p(cpm.loc[:, keep])
    cells = sc_norm(X[:, np.where(keep.values)[0]])
    return L, lab.loc[L.index], cells, g.obs.person.values


def sc_norm(X):
    s = np.asarray(X.sum(axis=1)).ravel()
    s[s == 0] = 1
    return sp.diags(1e4 / s) @ X


def hedges(L, pos):
    a, b = L[~pos], L[pos]
    na, nb = len(a), len(b)
    sd = np.sqrt(((na - 1) * a.var(0, ddof=1) + (nb - 1) * b.var(0, ddof=1)) / (na + nb - 2))
    g = (b.mean(0) - a.mean(0)) / np.where(sd > 0, sd, np.inf)
    return g * (1 - 3 / (4 * (na + nb) - 9))


def shap_measures(L, pos, rng, repeats):
    imp = np.zeros(L.shape[1])
    aucs = []
    for _ in range(repeats):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(1e9))).split(L, pos):
            mu, sd = L[tr].mean(0), L[tr].std(0)
            sd[sd == 0] = 1
            clf = LogisticRegression(C=1.0, max_iter=2000).fit((L[tr] - mu) / sd, pos[tr])
            xs = (L[te] - mu) / sd
            imp += np.abs(clf.coef_[0] * (xs - ((L[tr] - mu) / sd).mean(0))).sum(0)
            aucs.append((te, clf.decision_function(xs)))
    s = np.sort(imp)[::-1] / imp.sum()
    score = np.zeros(len(pos))
    for te, d in aucs:
        score[te] += d
    return dict(shap_top1=s[0], shap_top10=s[:10].sum(), shap_top100=s[:100].sum(), cv_auc=roc_auc_score(pos, score))


def person_consistency(L, pos):
    ok = []
    for i in range(len(pos)):
        m = np.ones(len(pos), bool)
        m[i] = False
        g = hedges(L[m], pos[m])
        top = np.argsort(-np.abs(g))[:20]
        mid = (L[m][pos[m]][:, top].mean(0) + L[m][~pos[m]][:, top].mean(0)) / 2
        side = np.sign(L[i, top] - mid) == np.sign(g[top]) * (1 if pos[i] else -1)
        ok.append(side.mean())
    return float(np.mean(ok))


def cell_auc(cells, cell_person, people, pos, top, g):
    sel = np.isin(cell_person, people)
    cp = cell_person[sel]
    y = np.isin(cp, people[pos]).astype(int)
    w = 1 / pd.Series(cp).map(pd.Series(cp).value_counts()).values
    Xc = cells[sel][:, top].toarray()
    Xc = np.log1p(Xc)
    return float(np.mean([roc_auc_score(y, np.sign(g[t]) * Xc[:, k], sample_weight=w) for k, t in enumerate(top)]))


def measures(L, pos, people, cells, cell_person, rng, repeats):
    g = hedges(L, pos)
    top = np.argsort(-np.abs(g))[:20]
    y = pos.astype(float) - pos.mean()
    Lc = L - L.mean(0)
    den = np.sqrt((Lc ** 2).sum(0) * (y ** 2).sum())
    r2 = ((y @ Lc) / np.where(den > 0, den, np.inf)) ** 2
    out = dict(max_g=np.nanmax(np.abs(g)), n_g1=int(np.sum(np.abs(g) > 1)), n_g2=int(np.sum(np.abs(g) > 2)),
               person_consistency=person_consistency(L, pos), cell_auc=cell_auc(cells, cell_person, people, pos, top, g),
               n_r2_03=int(np.nansum(r2 > 0.3)))
    out.update(shap_measures(L, pos, rng, repeats))
    return out, g


def main(n_perm=200, n_draws=50):
    L, lab, cells, cell_person = load()
    genes = L.columns.values
    rng = np.random.default_rng(config.SEED)
    print(f"people {len(L)}, genes {L.shape[1]}", flush=True)
    women_yo = lab.index[(lab.sex == "female") & lab.grp.isin(["young", "old"])].values
    u60 = lab.index[lab.grp.isin(["young", "middle"])].values
    men_u60 = np.intersect1d(u60, lab.index[lab.sex == "male"])
    women_u60 = np.intersect1d(u60, lab.index[lab.sex == "female"])

    def run_age(old_people, repeats):
        people = women_yo
        pos = np.isin(people, old_people)
        return measures(L.loc[people].values, pos, people, cells, cell_person, rng, repeats)

    def run_sex(men, women, repeats):
        people = np.concatenate([rng.choice(women, N_YOUNG, replace=False), rng.choice(men, N_OLD, replace=False)])
        pos = np.isin(people, men)
        return measures(L.loc[people].values, pos, people, cells, cell_person, rng, repeats)

    old = lab.index[lab.grp == "old"].values
    age_obs, g_age = run_age(old, 10)
    sex_runs = [run_sex(men_u60, women_u60, 10) for _ in range(n_draws)]
    sex_obs = pd.DataFrame([r[0] for r in sex_runs]).mean().to_dict()
    g_sex = np.mean([r[1] for r in sex_runs], axis=0)
    print("age", {k: round(float(v), 3) for k, v in age_obs.items()}, flush=True)
    print("sex", {k: round(float(v), 3) for k, v in sex_obs.items()}, flush=True)

    nulls = []
    for i in range(n_perm):
        na, _ = run_age(rng.choice(women_yo, N_OLD, replace=False), 2)
        pm = rng.choice(u60, len(men_u60), replace=False)
        ns, _ = run_sex(pm, np.setdiff1d(u60, pm), 2)
        nulls.append({**{f"age_{k}": v for k, v in na.items()}, **{f"sex_{k}": v for k, v in ns.items()}})
        if i % 20 == 0:
            print("perm", i, flush=True)
    N = pd.DataFrame(nulls)
    N.to_csv(T / "gur_sex_vs_age_genes_null.csv", index=False)

    rows = []
    for k in age_obs:
        na, ns = N[f"age_{k}"].values, N[f"sex_{k}"].values
        d_obs, d_null = sex_obs[k] - age_obs[k], ns - na
        rows.append(dict(measure=k, sex=sex_obs[k], sex_null_mean=ns.mean(), sex_p=((ns >= sex_obs[k]).sum() + 1) / (n_perm + 1),
                         age=age_obs[k], age_null_mean=na.mean(), age_p=((na >= age_obs[k]).sum() + 1) / (n_perm + 1),
                         diff=d_obs, diff_null_lo=np.percentile(d_null, 2.5), diff_null_hi=np.percentile(d_null, 97.5)))
    df = pd.DataFrame(rows)
    df.to_csv(T / "gur_sex_vs_age_genes.csv", index=False)
    top = pd.concat([pd.DataFrame({"trait": t, "gene": genes[np.argsort(-np.abs(g))[:20]],
                                   "g": g[np.argsort(-np.abs(g))[:20]]}) for t, g in (("sex", g_sex), ("age", g_age))])
    top.to_csv(T / "gur_sex_vs_age_genes_topgenes.csv", index=False)
    print(df.round(3).to_string(index=False))
    print(top.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
