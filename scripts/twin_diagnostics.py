"""Why are the held-out twin scores so small, and why does no generative twin beat pseudobulk? (2026-12-07)

Three checks, no retraining (uses the saved biolord fold models; MrVI is not re-run):

| Part | Question | How |
|---|---|---|
| A `variance` | How much of the between-person variation is age at all? | per subtype and gene, OLS of person pseudobulk (all 53 people) on age + sex + log cells + log UMI; partial R2 of each term; age vs 20 within-sex shuffles |
| B `scores` | Is the score diluted by non-age variation, and what is the ceiling? | pseudobulk twin on the same folds, scored 4 ways: as in the twin (raw); observed deviation adjusted for sex + log cells + log UMI (training fit); in-sample slopes (test people in the fit = ceiling); both |
| C `biolord` | Does linear extrapolation hurt biolord for old people? | saved fold models (real ages): prediction = decoded(age_std = dz) - decoded(0) (nonlinear) vs dz x [decoded(1) - decoded(0)] (as in the twin); raw and adjusted observed; plus how linear the decoded age curve is |

Outputs: results/tables/twin_diag_variance.csv, twin_diag_scores.csv, twin_diag_biolord.csv.
Usage: ~/.venvs/biolord/bin/python scripts/twin_diagnostics.py [--parts variance,scores,biolord] [--seeds 0,1,2]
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


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


tw = _load("mrvi_gur_twin", "mrvi_gur_twin.py")
bl = _load("biolord_gur_twin", "biolord_gur_twin.py")
mr = tw.mr
T = config.TABLE_DIR
COV = ["sex_m", "log_cells", "log_umi"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def design(people_std, ppl, age_col="age_z"):
    D = people_std.loc[ppl]
    return np.column_stack([np.ones(len(ppl)), D[age_col], D.sex_m, D.log_cells, D.log_umi])


def std_people(people, train):
    d = people.copy()
    d["sex_m"] = (d.sex == "male").astype(float)
    for c, src in [("age_z", "age"), ("log_cells", "log_cells"), ("log_umi", "log_umi")]:
        mu, sd = people.loc[train, src].mean(), people.loc[train, src].std()
        d[c] = (people[src] - mu) / sd
    return d


def rows_for(n, ppl, st):
    return [(p, st) for p in ppl if (p, st) in n.index and n[(p, st)] >= tw.MIN_CELLS]


def fit(pb, n, P, ppl, st, genes):
    rows = rows_for(n, ppl, st)
    if len(rows) < 8:
        return None
    beta = np.linalg.lstsq(design(P, [r[0] for r in rows]), pb.loc[rows, genes].values, rcond=None)[0]
    return pd.DataFrame(beta, index=["icpt", "age", "sex_m", "log_cells", "log_umi"], columns=genes)


# ---------------------------------------------------------------- A: variance decomposition
def part_variance(a, people, pb, n, genes, subtypes):
    allp = list(people.index)
    rng = np.random.default_rng(config.SEED + 4000)
    out = []
    for st in subtypes:
        rows = rows_for(n, allp, st)
        if len(rows) < 15:
            continue
        ppl = [r[0] for r in rows]
        Y = pb.loc[rows, genes].values
        Y = Y - Y.mean(0)
        sst = (Y ** 2).sum(0)
        Y, sst = Y[:, sst > 0], sst[sst > 0]                      # genes never detected in this subtype

        def r2(cols_P):
            X = np.column_stack([np.ones(len(ppl))] + cols_P)
            res = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
            return 1 - (res ** 2).sum(0) / sst

        def full_terms(P):
            terms = {"age": P.age_z.values, "sex": P.sex_m.values, "log_cells": P.log_cells.values,
                     "log_umi": P.log_umi.values}
            full = r2(list(terms.values()))
            part = {k: full - r2([v for kk, v in terms.items() if kk != k]) for k in terms}
            return full, part

        P = std_people(people, allp).loc[ppl]
        full, part = full_terms(P)
        null_age = []
        for _ in range(20):
            Ps = people.copy()
            Ps["age"] = mr.within_sex_perm(people, rng)
            na = full_terms(std_people(Ps, allp).loc[ppl])[1]["age"]
            null_age.append((np.median(na), np.mean(na), np.quantile(na, 0.9)))
        null_age = np.array(null_age)
        out.append(dict(subtype=st, n_people=len(ppl), r2_full=np.median(full),
                        **{f"partial_{k}": np.median(v) for k, v in part.items()},
                        partial_age_null=null_age[:, 0].mean(), partial_age_null_max=null_age[:, 0].max(),
                        age_mean=np.mean(part["age"]), age_mean_null=null_age[:, 1].mean(),
                        age_q90=np.quantile(part["age"], 0.9), age_q90_null=null_age[:, 2].mean(),
                        expected_partial_by_chance=1 / (len(ppl) - 5)))
        log("variance", st, "done")
    pd.DataFrame(out).to_csv(T / "twin_diag_variance.csv", index=False)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- B: score variants (pseudobulk twin)
def person_scores(pred_by_st, obs_by_st, n, p):
    vals, w = [], []
    for st, pred in pred_by_st.items():
        if st not in obs_by_st:
            continue
        o = obs_by_st[st]
        ok = np.isfinite(pred.values) & np.isfinite(o.values)
        if ok.sum() < 50 or np.nanstd(pred.values[ok]) == 0:
            continue
        vals.append(spearmanr(pred.values[ok], o.values[ok]).statistic)
        w.append(n[(p, st)])
    return np.average(vals, weights=w) if vals else np.nan


def observed(pb, n, P, train, p, st, genes, coefs, adjust):
    tr = rows_for(n, train, st)
    if (p, st) not in n.index or n[(p, st)] < tw.MIN_CELLS or not tr:
        return None
    o = pb.loc[(p, st), genes] - pb.loc[tr, genes].mean()
    if adjust and coefs is not None:
        # remove the training-fit effects of sex, cells and depth (relative to the training mean)
        trp = [r[0] for r in tr]
        for c in COV:
            o = o - (P.at[p, c] - P.loc[trp, c].mean()) * coefs.loc[c]
    return o


def part_scores(people, pb, n, genes, subtypes, seeds, folds_k=5):
    out = []
    for seed in seeds:
        folds = tw.make_folds(people, folds_k, seed)
        for f in range(folds_k):
            test, train = list(folds.index[folds == f]), list(folds.index[folds != f])
            P = std_people(people, train)
            fits_tr = {st: fit(pb, n, P, train, st, genes) for st in subtypes}
            fits_all = {st: fit(pb, n, P, list(people.index), st, genes) for st in subtypes}
            for p in test:
                dz = P.at[p, "age_z"]
                for slopes_name, fits in [("cv", fits_tr), ("in_sample", fits_all)]:
                    for adjust in [False, True]:
                        pred, obs = {}, {}
                        for st in subtypes:
                            if fits[st] is None or fits_tr[st] is None:
                                continue
                            o = observed(pb, n, P, train, p, st, genes, fits_tr[st], adjust)
                            if o is None:
                                continue
                            pred[st], obs[st] = dz * fits[st].loc["age"], o
                        out.append(dict(seed=seed, fold=f, person=p, age=people.at[p, "age"], weight=abs(dz),
                                        slopes=slopes_name, observed="adjusted" if adjust else "raw",
                                        score=person_scores(pred, obs, n, p)))
        log("scores seed", seed, "done")
    d = pd.DataFrame(out)
    d.to_csv(T / "twin_diag_scores_people.csv", index=False)
    return d


# ---------------------------------------------------------------- C: biolord linearity
def part_biolord(a, people, pb, n, genes, subtypes, seeds, folds_k=5):
    out, curve = [], []
    for seed in seeds:
        folds = tw.make_folds(people, folds_k, seed)
        for f in range(folds_k):
            test, train = list(folds.index[folds == f]), list(folds.index[folds != f])
            mdir = bl.MODELS / f"fold{f}_real_seed{seed}"
            if not (mdir / "model.pt").exists():
                log("missing", mdir)
                continue
            a_tr = a[a.obs.person.isin(train).values].copy()
            b, _ = bl.prepare(a_tr, people.age, train)
            m = bl.train_model(b, seed, 200, mdir)               # loads, never trains here
            P = std_people(people, train)
            fits_tr = {st: fit(pb, n, P, train, st, genes) for st in subtypes}
            grid = [-1.5, -1.0, 0.0, 1.0, 2.0, 2.5]
            dec = {g: pd.DataFrame(bl.decode_at(m, b, g), columns=b.var_names)
                   .groupby(b.obs.subtype.values, observed=True).mean() for g in grid}
            base = dec[0.0]
            step1 = (dec[1.0] - base).reindex(columns=genes)
            step2 = (dec[2.0] - dec[1.0]).reindex(columns=genes)
            for st in step1.index:
                curve.append(dict(seed=seed, fold=f, subtype=st,
                                  corr_step_0to1_vs_1to2=np.corrcoef(step1.loc[st], step2.loc[st])[0, 1],
                                  size_ratio_1to2_over_0to1=float(np.abs(step2.loc[st]).mean()
                                                                  / np.abs(step1.loc[st]).mean())))
            for p in test:
                dz = P.at[p, "age_z"]
                # exact decode at the person's own standardised age (biolord decodes any value)
                dec_p = pd.DataFrame(bl.decode_at(m, b, dz), columns=b.var_names) \
                    .groupby(b.obs.subtype.values, observed=True).mean()
                for kind in ["linear", "nonlinear"]:
                    for adjust in [False, True]:
                        pred, obs = {}, {}
                        for st in subtypes:
                            if st not in step1.index:
                                continue
                            o = observed(pb, n, P, train, p, st, genes, fits_tr[st], adjust)
                            if o is None:
                                continue
                            pred[st] = (dz * step1.loc[st] if kind == "linear"
                                        else (dec_p.loc[st] - base.loc[st]).reindex(genes))
                            obs[st] = o
                        out.append(dict(seed=seed, fold=f, person=p, age=people.at[p, "age"], weight=abs(dz),
                                        prediction=kind, observed="adjusted" if adjust else "raw",
                                        score=person_scores(pred, obs, n, p)))
            log(f"biolord seed {seed} fold {f} done")
    pd.DataFrame(curve).to_csv(T / "twin_diag_biolord_curve.csv", index=False)
    d = pd.DataFrame(out)
    d.to_csv(T / "twin_diag_biolord_people.csv", index=False)
    return d


def part_null(people, pb, n, genes, subtypes, seeds, n_null=50, folds_k=5):
    """Shuffled-age null (within sex, training people only) for the CV pseudobulk score, raw and adjusted."""
    out = []
    for seed in seeds:
        folds = tw.make_folds(people, folds_k, seed)
        rng = np.random.default_rng(config.SEED + 5000 + seed)
        acc = np.zeros((n_null + 1, 2, 2))                   # run x (raw, adjusted) x (sum, weight)
        for f in range(folds_k):
            test, train = list(folds.index[folds == f]), list(folds.index[folds != f])
            P = std_people(people, train)
            fits_real = {st: fit(pb, n, P, train, st, genes) for st in subtypes}
            obs = {(p, st, adj): observed(pb, n, P, train, p, st, genes, fits_real[st], adj)
                   for p in test for st in subtypes if fits_real[st] is not None for adj in (False, True)}
            for i in range(n_null + 1):
                if i == 0:
                    Pi = P
                else:
                    sh = people.copy()
                    sh.loc[train, "age"] = mr.within_sex_perm(people.loc[train], rng).values
                    Pi = P.copy()
                    Pi["age_z"] = std_people(sh, train).age_z   # test people keep their real age
                fits = fits_real if i == 0 else {st: fit(pb, n, Pi, train, st, genes) for st in subtypes}
                for p in test:
                    dz = P.at[p, "age_z"]
                    for j, adj in enumerate((False, True)):
                        pred = {st: dz * fits[st].loc["age"] for st in subtypes
                                if fits[st] is not None and obs.get((p, st, adj)) is not None}
                        sc = person_scores(pred, {st: obs[(p, st, adj)] for st in pred}, n, p)
                        if np.isfinite(sc):
                            acc[i, j] += [sc * abs(dz), abs(dz)]
        r = acc[:, :, 0] / acc[:, :, 1]
        for j, name in enumerate(("raw", "adjusted")):
            nl = r[1:, j]
            out.append(dict(seed=seed, observed=name, score_real=r[0, j], null_mean=nl.mean(), null_sd=nl.std(),
                            z=(r[0, j] - nl.mean()) / nl.std(), p=(1 + (nl >= r[0, j]).sum()) / (1 + n_null)))
        log("null seed", seed, "done")
    d = pd.DataFrame(out)
    d.to_csv(T / "twin_diag_null.csv", index=False)
    return d


def part_biolord_null(a, people, pb, n, genes, subtypes, seeds, n_null=10, folds_k=5):
    """Nonlinear biolord readout (decode at the person's own age) vs the saved shuffled-age models of each fold.
    Decoding overrides age_std, so the training cells can be prepared with real ages for every model."""
    out = []
    for seed in seeds:
        folds = tw.make_folds(people, folds_k, seed)
        acc = np.zeros((n_null + 1, 2, 2))
        for f in range(folds_k):
            test, train = list(folds.index[folds == f]), list(folds.index[folds != f])
            a_tr = a[a.obs.person.isin(train).values].copy()
            b, _ = bl.prepare(a_tr, people.age, train)
            P = std_people(people, train)
            fits_tr = {st: fit(pb, n, P, train, st, genes) for st in subtypes}
            for i, run in enumerate(["real"] + [f"shuffled_{k}" for k in range(n_null)]):
                m = bl.train_model(b, seed, 200, bl.MODELS / f"fold{f}_{run}_seed{seed}")
                base = pd.DataFrame(bl.decode_at(m, b, 0.0), columns=b.var_names) \
                    .groupby(b.obs.subtype.values, observed=True).mean()
                for p in test:
                    dz = P.at[p, "age_z"]
                    d = (pd.DataFrame(bl.decode_at(m, b, dz), columns=b.var_names)
                         .groupby(b.obs.subtype.values, observed=True).mean() - base).reindex(columns=genes)
                    for j, adj in enumerate((False, True)):
                        pred, obs = {}, {}
                        for st in d.index:
                            o = observed(pb, n, P, train, p, st, genes, fits_tr.get(st), adj)
                            if o is not None:
                                pred[st], obs[st] = d.loc[st], o
                        sc = person_scores(pred, obs, n, p)
                        if np.isfinite(sc):
                            acc[i, j] += [sc * abs(dz), abs(dz)]
            log(f"biolord null seed {seed} fold {f} done")
        r = acc[:, :, 0] / acc[:, :, 1]
        for j, name in enumerate(("raw", "adjusted")):
            nl = r[1:, j]
            out.append(dict(seed=seed, readout="nonlinear", observed=name, score_real=r[0, j], null_mean=nl.mean(),
                            null_sd=nl.std(), z=(r[0, j] - nl.mean()) / nl.std(),
                            p=(1 + (nl >= r[0, j]).sum()) / (1 + n_null)))
    d = pd.DataFrame(out)
    d.to_csv(T / "twin_diag_biolord_null.csv", index=False)
    return d


def summarise(d, keys):
    d = d.dropna(subset=["score"]).copy()
    d["group"] = np.where(d.age >= 60, "old", "young+middle")
    w = d.groupby(keys + ["seed"]).apply(lambda g: np.average(g.score, weights=g.weight), include_groups=False)
    tab = w.unstack("seed")
    tab = tab.assign(mean=tab.mean(1))
    grp = d.groupby(keys + ["group"]).score.mean().unstack("group")
    return tab.join(grp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="variance,scores,biolord")
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    parts, seeds = args.parts.split(","), [int(s) for s in args.seeds.split(",")]
    a = mr.load_design("balanced")
    people = a.obs.drop_duplicates("person").set_index("person")[["age", "sex", "log_cells", "log_umi"]]
    people = people.astype({"sex": str})
    subtypes = sorted(a.obs.subtype.unique())
    genes_all = pd.Index(a.var_names)
    genes = genes_all[np.argsort(np.asarray(a.X.mean(0)).ravel())[::-1][:tw.N_GENES]]
    pb, n = tw.pseudobulk(a, genes_all)
    if "variance" in parts:
        v = part_variance(a, people, pb, n, genes, subtypes)
        print(v.round(3).to_string(index=False))
    if "scores" in parts:
        s = summarise(part_scores(people, pb, n, genes, subtypes, seeds), ["slopes", "observed"])
        s.to_csv(T / "twin_diag_scores.csv")
        print(s.round(3).to_string())
    if "null" in parts:
        print(part_null(people, pb, n, genes, subtypes, seeds).round(3).to_string(index=False))
    if "biolord_null" in parts:
        print(part_biolord_null(a, people, pb, n, genes, subtypes, seeds).round(3).to_string(index=False))
    if "biolord" in parts:
        s = summarise(part_biolord(a, people, pb, n, genes, subtypes, seeds), ["prediction", "observed"])
        s.to_csv(T / "twin_diag_biolord.csv")
        print(s.round(3).to_string())
        c = pd.read_csv(T / "twin_diag_biolord_curve.csv")
        print(c.groupby("seed")[["corr_step_0to1_vs_1to2", "size_ratio_1to2_over_0to1"]].median().round(3))


if __name__ == "__main__":
    main()
