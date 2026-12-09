"""Counterfactual-ageing twin with held-out validation (option A, 2026-12-06; follows run_mrvi_gur.py).

Question: can a model learned on some people predict how UNSEEN people's fibroblasts differ with age, better than the
same model with shuffled ages, and better than a simple pseudobulk regression?

| Step | How |
|---|---|
| Folds | 5 folds of PEOPLE, stratified by age group (young < 40 / middle / old >= 60) and sex; balanced design (one sample per person, <= 150 cells) |
| Twin (MrVI) | MrVI trained on the training people only (same settings as run_mrvi_gur.py); per-cell age LFC (DE on age + sex + log cells + log UMI, normalised design) averaged per subtype = age slope per gene and subtype |
| Baseline (pseudobulk) | per subtype, person pseudobulk log CPM of the training people regressed on the same standardised covariates; age coefficient = slope |
| Prediction for a held-out person p | predicted deviation = slope x (age_p - training mean) / training SD, per subtype |
| Observed deviation | p's pseudobulk log CPM in that subtype minus the training people's mean (subtypes where p has >= 10 cells; 1,000 most expressed genes) |
| Score | Spearman(predicted, observed) over genes, per person and subtype; mean over subtypes (cell-weighted), then over people weighted by abs(standardised age difference) |
| Null | slopes from within-sex shuffled TRAINING ages (same models; `--n-null` per fold); the same shuffles for both twins |

| Output (results/tables/) | Content |
|---|---|
| mrvi_gur_twin.csv | seed, twin (mrvi / pseudobulk), score real, null mean / sd, z, p |
| mrvi_gur_twin_people.csv | seed, fold, person, age, twin, score per held-out person (real) |

Usage: python scripts/mrvi_gur_twin.py [--seed 0] [--folds 5] [--n-null 50] [--epochs 400]
Models: <data>/models/mrvi_gur/twin_fold<f>_seed<s>/
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

_spec = importlib.util.spec_from_file_location("run_mrvi_gur", Path(__file__).with_name("run_mrvi_gur.py"))
mr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mr)

T = config.TABLE_DIR
COVS = ["age_cov", "sex", "log_cells", "log_umi"]
MIN_CELLS = 10
N_GENES = 1000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def make_folds(people, k, seed):
    rng = np.random.default_rng(config.SEED + seed)
    grp = np.where(people.age < 40, "young", np.where(people.age >= 60, "old", "middle"))
    fold = pd.Series(0, index=people.index)
    i = 0
    for _, idx in people.groupby([grp, people.sex.values]).groups.items():
        idx = rng.permutation(np.asarray(idx))
        for p in idx:
            fold[p] = i % k
            i += 1
    return fold


def pseudobulk(a, genes):
    """log CPM per (person, subtype) on all genes, then the chosen genes; and cell counts."""
    X = a.X.tocsr()
    key = a.obs.person.astype(str) + "|" + a.obs.subtype.astype(str)
    codes, uniq = pd.factorize(key)
    import scipy.sparse as sp
    M = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(uniq), len(codes)))
    S = np.asarray((M @ X).todense())
    cpm = np.log1p(S / S.sum(1, keepdims=True) * 1e6)
    pb = pd.DataFrame(cpm, index=uniq, columns=a.var_names)[genes]
    n = pd.Series(np.bincount(codes), index=uniq)
    idx = pd.MultiIndex.from_tuples([tuple(k.split("|")) for k in uniq], names=["person", "subtype"])
    pb.index, n.index = idx, idx
    return pb, n


def standardise(people, train, cols):
    d = people.copy()
    for c in cols:
        mu, sd = people.loc[train, c].mean(), people.loc[train, c].std()
        d[c] = (people[c] - mu) / sd
    return d


def pb_slopes(pb, n, people_std, train, subtypes):
    """Per subtype: OLS of training people's pseudobulk on standardised age + sex + log cells + log UMI."""
    out = {}
    for st in subtypes:
        rows = [(p, st) for p in train if (p, st) in n.index and n[(p, st)] >= MIN_CELLS]
        if len(rows) < 8:
            continue
        ppl = [r[0] for r in rows]
        D = people_std.loc[ppl]
        X = np.column_stack([np.ones(len(ppl)), D.age_cov, (D.sex == "male").astype(float), D.log_cells, D.log_umi])
        Y = pb.loc[rows].values
        beta = np.linalg.lstsq(X, Y, rcond=None)[0]
        out[st] = pd.Series(beta[1], index=pb.columns)
    return out


def mrvi_slopes(model, a_train, age_by_person, mc, subtypes):
    a_train.obs["age_cov"] = a_train.obs.person.map(age_by_person).astype(float).values
    model.update_sample_info(a_train)
    r = model.differential_expression(a_train, sample_cov_keys=COVS, delta=None, mc_samples=mc, store_lfc=True,
                                      store_lfc_metadata_subset=["age_cov"])
    lfc = pd.DataFrame(r.lfc.sel(covariate_sub="age_cov").values, index=a_train.obs_names, columns=r.gene.values)
    per = lfc.groupby(a_train.obs.subtype.values).mean()
    return {st: per.loc[st] for st in subtypes if st in per.index}


def score(slopes, pb, n, people, train, test, genes):
    """Weighted mean Spearman(predicted, observed deviation) over held-out people; also per person."""
    mu_age, sd_age = people.loc[train, "age"].mean(), people.loc[train, "age"].std()
    per_person = {}
    for p in test:
        dz = (people.at[p, "age"] - mu_age) / sd_age
        vals, w = [], []
        for st, sl in slopes.items():
            if (p, st) not in n.index or n[(p, st)] < MIN_CELLS:
                continue
            tr = [(q, st) for q in train if (q, st) in n.index and n[(q, st)] >= MIN_CELLS]
            obs = pb.loc[(p, st), genes] - pb.loc[tr, genes].mean()
            pred = dz * sl.reindex(genes)
            ok = np.isfinite(pred.values) & np.isfinite(obs.values)
            if ok.sum() < 50 or np.nanstd(pred.values[ok]) == 0:
                continue
            vals.append(spearmanr(pred.values[ok], obs.values[ok]).statistic)
            w.append(n[(p, st)])
        if vals:
            per_person[p] = (np.average(vals, weights=w), abs(dz))
    s = pd.DataFrame(per_person, index=["score", "weight"]).T
    if s.empty:
        return np.nan, pd.Series(dtype=float)
    return np.average(s.score, weights=s.weight), s.score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-null", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--mc", type=int, default=20)
    args = ap.parse_args()
    import scvi
    from scvi.external import MRVI
    a = mr.load_design("balanced")
    people = a.obs.drop_duplicates("person").set_index("person")[["age", "sex", "log_cells", "log_umi"]]
    people = people.astype({"sex": str})
    subtypes = sorted(a.obs.subtype.unique())
    genes_all = pd.Index(a.var_names)
    expr = np.asarray(a.X.mean(0)).ravel()
    genes = genes_all[np.argsort(expr)[::-1][:N_GENES]]
    pb, n = pseudobulk(a, genes_all)
    folds = make_folds(people, args.folds, args.seed)
    log("folds (people, old):", {f: (int((folds == f).sum()), int(((folds == f) & (people.age >= 60)).sum()))
                                 for f in range(args.folds)})
    rng = np.random.default_rng(config.SEED + 1000 + args.seed)

    real = {"mrvi": [], "pseudobulk": []}       # per fold: (weighted sum, weight sum)
    null = {"mrvi": np.zeros((args.n_null, 2)), "pseudobulk": np.zeros((args.n_null, 2))}
    rows_people = []
    tot = {"mrvi": [0.0, 0.0], "pseudobulk": [0.0, 0.0]}
    for f in range(args.folds):
        test = list(folds.index[folds == f])
        train = list(folds.index[folds != f])
        a_tr = a[a.obs.person.isin(train).values].copy()
        out = mr.MODELS / f"twin_fold{f}_seed{args.seed}"
        scvi.settings.seed = args.seed
        if (out / "model.pt").exists():
            model = MRVI.load(out, adata=a_tr)
        else:
            MRVI.setup_anndata(a_tr, sample_key="person", labels_key="subtype")
            model = MRVI(a_tr)
            model.train(max_epochs=args.epochs, batch_size=256)
            model.save(out, overwrite=True, save_anndata=False)
        log(f"fold {f}: model ready ({len(train)} train / {len(test)} test people)")
        std = standardise(people, train, ["log_cells", "log_umi"])

        def both(age_series):
            std_age = std.copy()
            std_age["age_cov"] = (age_series - age_series.loc[train].mean()) / age_series.loc[train].std()
            return {"mrvi": mrvi_slopes(model, a_tr, age_series.loc[train], args.mc, subtypes),
                    "pseudobulk": pb_slopes(pb, n, std_age, train, subtypes)}

        sl = both(people.age)
        for twin, s in sl.items():
            sc, per = score(s, pb, n, people, train, test, genes)
            w = per.index.map(lambda p: abs((people.at[p, "age"] - people.loc[train, "age"].mean())
                                            / people.loc[train, "age"].std()))
            tot[twin][0] += float(np.sum(per.values * w))
            tot[twin][1] += float(np.sum(w))
            for p, v in per.items():
                rows_people.append(dict(seed=args.seed, fold=f, person=p, age=people.at[p, "age"], twin=twin, score=v))
        for i in range(args.n_null):
            perm = mr.within_sex_perm(people.loc[train], rng)
            ages = people.age.copy()
            ages.loc[train] = perm.values
            for twin, s in both(ages).items():
                sc, per = score(s, pb, n, people, train, test, genes)
                w = per.index.map(lambda p: abs((people.at[p, "age"] - people.loc[train, "age"].mean())
                                                / people.loc[train, "age"].std()))
                null[twin][i] += [float(np.sum(per.values * w)), float(np.sum(w))]
        log(f"fold {f}: done; running real score",
            {k: round(v[0] / v[1], 3) for k, v in tot.items()})

    rows = []
    for twin in tot:
        r = tot[twin][0] / tot[twin][1]
        nl = null[twin][:, 0] / null[twin][:, 1]
        rows.append(dict(seed=args.seed, twin=twin, score_real=r, null_mean=nl.mean(), null_sd=nl.std(),
                         z=(r - nl.mean()) / nl.std(), p=(1 + (nl >= r).sum()) / (1 + len(nl)),
                         n_people=len(people), n_null=args.n_null))
    res = pd.DataFrame(rows)
    print(res.round(3).to_string(index=False), flush=True)
    import fcntl
    with open(config.PROCESSED_DIR / ".mrvi_gur.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, tab in [("mrvi_gur_twin", res), ("mrvi_gur_twin_people", pd.DataFrame(rows_people))]:
            fp = T / f"{name}.csv"
            old = pd.read_csv(fp) if fp.exists() else pd.DataFrame(columns=tab.columns)
            old = old[old.seed != args.seed] if len(old) else old
            pd.concat([old, tab]).sort_values("seed", kind="stable").to_csv(fp, index=False)


if __name__ == "__main__":
    main()
