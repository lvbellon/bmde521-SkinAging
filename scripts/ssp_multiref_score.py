"""Amendment 5 scoring: does an age probe trained only on scSemiProfiler-generated GTEx people separate real old from
young Gur women?

| Item | Choice |
|---|---|
| space | real Gur cells: total 1e4, log1p, the project's genes, PCA 50 (fitted on real Gur cells only); generated cells (same scale) log1p and projected |
| probe | StandardScaler + logistic regression on generated cells, old (60-79) vs young (20-39) GTEx women, each donor weighted equally |
| score | person mean of the probe's decision value on real Gur cells; AUC 17 young vs 7 old women; 95 % CI 4,000 person bootstraps |
| null | 200 retrainings with GTEx ages shuffled among the generated donors |
| diagnostics (not claims) | 5-fold donor-level CV AUC inside the generated GTEx people; same on the GTEx bulk rows themselves |

Output: results/tables/semiprofiler_gtex.csv. Run with ~/.venvs/skin-main/bin/python. Usage: python scripts/score_semiprofiler_gtex.py
"""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

OUT = Path.home() / "bmde521_data" / "semiprofiler"
P = OUT / "gtex_fibro_multiref"   # Phase 2 M: 4 Skin Explorer references


def auc(y, o):
    return (np.sign(o[None, :] - y[:, None]) + 1).mean() / 2


def fit(X, y, w):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    m.fit(X, y, logisticregression__sample_weight=w)
    return m


def main(n_perm=200, n_boot=4000):
    genes = np.load(P / "hvgenes.npy", allow_pickle=True).astype(str)
    allg = pd.read_csv(OUT / "gur_genes.csv").iloc[:, 0].astype(str).values
    obs = pd.read_csv(OUT / "gur_obs.csv", index_col=0)
    X = sp.load_npz(OUT / "gur_counts.npz").tocsr().astype(np.float64)
    s = np.asarray(X.sum(1)).ravel()
    X = sp.diags(1e4 / s) @ X
    idx = pd.Index(allg).get_indexer(genes)
    real = np.log1p(np.asarray(X[:, idx].todense()))
    pca = PCA(50, random_state=config.SEED).fit(real)
    zr = pca.transform(real)

    tg = pd.read_csv(P / "targets.csv")
    ref = "4 Skin Explorer references"
    Z, donor, lab = [], [], []
    for s_, grp, r_ in zip(tg["sample"], tg.group, tg.reference_id):
        f = P / "inferreddata" / f"{r_}_to_{s_}.npy"
        if not f.exists():
            continue
        g = np.load(f)
        Z.append(pca.transform(np.log1p(np.clip(g, 0, None))))
        donor += [s_] * len(g)
        lab += [int(grp == "old")] * len(g)
    Z, donor, lab = np.vstack(Z), np.array(donor), np.array(lab)
    w = 1 / pd.Series(donor).map(pd.Series(donor).value_counts()).values
    dons = pd.Series(lab, index=donor).groupby(level=0).first()
    print(f"generated donors {len(dons)} ({dons.sum()} old), cells {len(Z)}", flush=True)

    women = obs[obs.sex == "female"]
    keep = women.age_group.isin(["young", "old"])
    pw = women[keep].person.values
    zw = zr[obs.index.get_indexer(women[keep].index)]
    old_people = np.unique(pw[women[keep].age_group.values == "old"])

    def gur_auc(model):
        dv = pd.Series(model.decision_function(zw)).groupby(pw).mean()
        o = dv.index.isin(old_people)
        return auc(dv.values[~o], dv.values[o]), dv, o

    m = fit(Z, lab, w)
    a_obs, dv, o = gur_auc(m)
    rng = np.random.default_rng(config.SEED)
    y_, o_ = dv.values[~o], dv.values[o]
    bs = [auc(rng.choice(y_, len(y_)), rng.choice(o_, len(o_))) for _ in range(n_boot)]
    nl = []
    for k in range(n_perm):
        perm = pd.Series(rng.permutation(dons.values), index=dons.index)
        nl.append(gur_auc(fit(Z, perm.reindex(donor).values, w))[0])
        if k % 50 == 0:
            print("perm", k, flush=True)
    nl = np.array(nl)

    # diagnostics: does age survive inside generated GTEx people, and inside the GTEx bulk rows?
    def donor_cv(feats, labels, groups):
        sc_ = pd.Series(0.0, index=dons.index)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(dons.index, dons.values):
            trd, ted = dons.index[tr], dons.index[te]
            mt = np.isin(groups, trd)
            mm = fit(feats[mt], labels[mt], (w if len(feats) == len(w) else np.ones(len(feats)))[mt])
            for d in ted:
                sc_[d] = mm.decision_function(feats[groups == d]).mean()
        return roc_auc_score(dons.values, sc_.values)
    cv_gen = donor_cv(Z, lab, donor)
    bulk = ad.read_h5ad(P / "processed_bulkdata.h5ad")
    bx = np.asarray(bulk.X)
    bids = bulk.obs.sample_ids.values.astype(str)
    sel = np.isin(bids, dons.index)
    cv_bulk = donor_cv(bx[sel], dons.reindex(bids[sel]).values, bids[sel])

    row = dict(n_gtex_donors=len(dons), n_gtex_old=int(dons.sum()), auc=a_obs, ci_lo=np.percentile(bs, 2.5),
               ci_hi=np.percentile(bs, 97.5), null_mean=nl.mean(), p_perm=((nl >= a_obs - 1e-12).sum() + 1) / (n_perm + 1),
               diag_cv_auc_generated=cv_gen, diag_cv_auc_gtex_bulk=cv_bulk, reference=ref, n_young=len(y_), n_old=len(o_))
    pd.DataFrame([row]).to_csv(config.TABLE_DIR / "p2_semiprofiler_multiref.csv", index=False)
    print(pd.Series(row).to_string())


if __name__ == "__main__":
    main()
