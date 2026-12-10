"""Amendment 7, EXPLORATORY (2026-12-09; the SIDISH gate was closed, built at the user's request): scVI-BulkAge.

The age loss of scVI-Age v2 gets its target from bulk data instead of recorded ages:
| Step | How |
|---|---|
| Bulk age model | ridge on GTEx v8 sun-exposed skin (all ages, both sexes; age = bin midpoint), log CPM over the integration genes shared with GTEx, each gene z-scored within GTEx; alpha by 5-fold CV inside GTEx |
| Bulk age per person | pseudobulk of each person's cells (Gur samples merged per person), log CPM, genes z-scored WITHIN dataset, ridge prediction, standardised over people |
| Arms | all: every adult person (Gur included; Ji, Boothby and children excluded as in v2), no recorded age used for the target; nogur: without Gur people; shuf: as all, GTEx ages shuffled before the ridge fit |
| Model | scVI-Age v2 unchanged (linear head, L2 0.01, person-balanced, per-dataset offset), lambda 10; seeds 0-2 |
Diagnostic: Spearman(bulk age, recorded age) over Skin Explorer adults; AUC of bulk age, Gur women old vs young.
Output: embeddings_gur/scvi_bulkage_{all,nogur,shuf}[_s1|_s2].npy, results/tables/scvi_bulkage_targets.csv,
results/tables/scvi_bulkage_diag.json. Usage: python scripts/run_scvi_bulkage.py [--smoke] [--arms ...] [--seeds ...]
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
import scipy.sparse as sp  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src import config, gur, scvi_age  # noqa: E402

GT = Path.home() / "bmde521_data" / "external" / "gtex"
GUR = "Gur_2022_external"
LAMBDA = 10.0


def gtex_skin():
    X = pd.read_csv(GT / "gene_reads_2017-06-05_v8_skin_sun_exposed_lower_leg.gct.gz", sep="\t", skiprows=2)
    X = X.drop(columns=["id", "Name"]).groupby("Description").sum().T
    subj = pd.Index(X.index.str.split("-").str[:2].str.join("-"))
    X = X[~subj.duplicated()]
    subj = X.index.str.split("-").str[:2].str.join("-")
    L = np.log1p(X.div(X.sum(axis=1), axis=0) * 1e6)
    ph = pd.read_csv(GT / "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt", sep="\t").set_index("SUBJID")
    return L, ph.loc[subj, "AGE"].str[:2].astype(float).values + 4.5


def zcols(M):
    s = M.std(axis=0)
    s[s == 0] = 1
    return (M - M.mean(axis=0)) / s


def bulk_targets(adata, shuffle_gtex, rng):
    L, age = gtex_skin()
    genes = [g for g in adata.var_names if g in L.columns]
    Zg = zcols(L[genes].values)
    y = rng.permutation(age) if shuffle_gtex else age
    ridge = RidgeCV(alphas=np.logspace(0, 5, 11), cv=5).fit(Zg, y)
    obs = gur.to_person_level(adata.obs)
    person = obs.donor_key.astype(str).values
    gi = [adata.var_names.get_loc(g) for g in genes]
    X = adata.X[:, gi].tocsr() if sp.issparse(adata.X) else sp.csr_matrix(adata.X[:, gi])
    codes, uniq = pd.factorize(person)
    P = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(uniq), len(codes)))
    pb = np.asarray((P @ X).todense())
    lc = np.log1p(pb / np.maximum(pb.sum(1, keepdims=True), 1) * 1e6)
    pinfo = obs.drop_duplicates("donor_key").set_index("donor_key").loc[uniq]
    ds = pinfo.dataset.astype(str).values
    Z = np.zeros_like(lc)
    for d in np.unique(ds):
        m = ds == d
        Z[m] = zcols(lc[m]) if m.sum() > 1 else 0.0
    pred = ridge.predict(Z)
    adult = ~(pinfo.age_used.astype(float) < config.ADULT_MIN).values     # unknown age counts as adult
    ok = adult & ~pd.Series(ds).isin(config.AGE_LABEL_EXCLUDED_DATASETS).values
    t = pd.Series(pred, index=uniq)
    t = (t - t[ok].mean()) / t[ok].std()
    tab = pd.DataFrame({"person": uniq, "dataset": ds, "bulk_age": t.values, "ok": ok,
                        "age_used": pinfo.age_used.values, "sex": pinfo.sex.astype(str).values,
                        "age_group": pinfo.age_group.astype(str).values})
    return tab, person, {"gtex_alpha": float(ridge.alpha_), "genes": len(genes), "gtex_n": len(y)}


def make_labels(tab, person, obs, arm):
    ok = tab.set_index("person").ok.copy()
    if arm == "nogur":
        ok[tab.set_index("person").dataset == GUR] = False
    keep = ok[ok].index
    t = tab.set_index("person").bulk_age
    t = (t - t[keep].mean()) / t[keep].std()
    m = pd.Series(person).isin(keep).values
    target = np.where(m, pd.Series(person).map(t).values, 0.0)
    n = pd.Series(person[m]).value_counts()
    w = np.where(m, 1.0 / pd.Series(person).map(n).fillna(1).values, 0.0)
    w = w / w[m].mean()
    return target.astype(np.float32), m.astype(np.float32), w.astype(np.float32)


def diagnostics(tab):
    se = tab[(tab.dataset != GUR) & tab.ok & tab.age_used.notna()]
    gw = tab[(tab.dataset == GUR) & (tab.sex == "female") & tab.age_group.isin(["young", "old"])]
    return {"spearman_skin_explorer": float(spearmanr(se.bulk_age, se.age_used.astype(float)).correlation),
            "n_skin_explorer": int(len(se)),
            "auc_gur_women": float(roc_auc_score(gw.age_group == "old", gw.bulk_age)),
            "n_gur_women": f"{int((gw.age_group == 'young').sum())} young / {int((gw.age_group == 'old').sum())} old"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--arms", nargs="*", default=["all", "nogur", "shuf"])
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    args = ap.parse_args()
    adata = ad.read_h5ad(config.GUR_DATA)
    adata.X = adata.X.tocsr()
    rng = np.random.default_rng(config.SEED)
    real, person, info = bulk_targets(adata, False, rng)
    shuf, _, info_s = bulk_targets(adata, True, rng)
    diag = {"real": {**info, **diagnostics(real)}, "shuffled_gtex": {**info_s, **diagnostics(shuf)}}
    print(json.dumps(diag, indent=1), flush=True)
    if not args.smoke:
        real.to_csv(config.TABLE_DIR / "scvi_bulkage_targets.csv", index=False)
        (config.TABLE_DIR / "scvi_bulkage_diag.json").write_text(json.dumps(diag, indent=1))
    sub = None
    if args.smoke:
        sub = np.random.default_rng(0).choice(adata.n_obs, 4000, replace=False)
    for arm in args.arms:
        tab = shuf if arm == "shuf" else real
        lab = make_labels(tab, person, adata.obs, "all" if arm == "shuf" else arm)
        for k in args.seeds:
            t0 = time.time()
            a, L = (adata, lab) if sub is None else (adata[sub].copy(), tuple(x[sub] for x in lab))
            scvi_age.age_labels = lambda obs, *_, _L=L, **__: _L       # bulk targets replace recorded ages
            z, model, rinfo = scvi_age.run_scvi_age(a, lambda_age=LAMBDA, smoke=args.smoke,
                                                    seed=config.SEED + k, version="v2")
            n = f"scvi_bulkage_{arm}" + (f"_s{k}" if k else "") + ("_smoke" if args.smoke else "")
            rinfo.update(arm=arm, seed=config.SEED + k, seconds=round(time.time() - t0),
                         target="GTEx bulk age (shuffled GTEx ages)" if arm == "shuf" else "GTEx bulk age")
            np.save(config.GUR_EMB / f"{n}.npy", z.astype(np.float32))
            np.save(config.GUR_EMB / f"{n}.obs_names.npy", np.asarray(a.obs_names, dtype=str))
            (config.GUR_EMB / f"{n}.json").write_text(json.dumps({"method": n, **rinfo}, indent=2, default=str))
            print(time.strftime("%H:%M:%S"), n, rinfo["n_donors_age_loss"], "people in loss,",
                  rinfo["seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
