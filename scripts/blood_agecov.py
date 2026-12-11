"""Amendment 16 (pre-registered 2026-12-11, docs/amendment16_17_preregistration.md): scVI-AgeCov, age as a protected
continuous decoder covariate in scVI. Readout = per-gene age effect, scored against an independent reference
(OneK1K people outside the subsample). Same subsamples, people and 3,000 HVG as Amendment 15.

Run (skin-main env, from the repo root):
  python scripts/blood_agecov.py fit [--levels strong partial balanced] [--smoke]   # scVI runs, cached per arm
  python scripts/blood_agecov.py score                                              # Design A tables + decision
  python scripts/blood_agecov.py designb [--smoke]                                  # Design B (simulated age)

| Arm (16.5) | Age effect per gene |
|---|---|
| scVI-AgeCov | mean over cells of log(decoded expression at age 70) - log(at age 30), own dataset and sex kept |
| scVI-AgeCov, shuffled | same, ages permuted among people within dataset x sex (seed 0) |
| scVI (no age) | pseudobulk (person mean) of decoded expression with transform_batch = OneK1K, log1p, OLS ~ sex + old |
| Classical pseudobulk | summed raw counts per person, log1p(CPM), OLS ~ dataset + sex + old (baseline to beat) |
| Naive pseudobulk | same, OLS ~ sex + old |
Reference (16.4): OneK1K young/old people not in the subsample, log1p(CPM), OLS ~ sex + old; genes = subsample HVG
with CPM >= 1 in >= 20 % of reference people; 1,000 bootstraps of reference people (young, old resampled apart).
CPM uses each person's total counts over all genes (Design A). log CPM = log1p(CPM) throughout.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import blood_confounding as bc  # noqa: E402

from src import config  # noqa: E402

OUT = bc.D / "agecov"
TAB = config.TABLE_DIR
ARMS_SCVI = ["agecov", "agecov_shuffled", "scvi"]
ARMS = ["agecov", "agecov_shuffled", "scvi", "classical", "naive"]
NAMES = {"agecov": "scVI-AgeCov", "agecov_shuffled": "scVI-AgeCov, shuffled ages", "scvi": "scVI (no age)",
         "classical": "Classical pseudobulk ~ dataset + sex + old", "naive": "Naive pseudobulk ~ sex + old"}
N_REF_BOOT = 1000
N_DRAW_BOOT = 1000
AGE_OLD, AGE_YOUNG = 70.0, 30.0
TOP = 200


def log(*a):
    bc.log(*a)


# ------------------------------------------------------------------ helpers (tested)
def ols_coef(Y, design, col):
    """Per-gene OLS; Y people x genes, design DataFrame (intercept added). Returns the coefficient of `col`,
    or NaN for every gene if the design is rank-deficient (effect not identifiable)."""
    X = np.column_stack([np.ones(len(design)), design.values.astype(float)])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return np.full(Y.shape[1], np.nan)
    beta = np.linalg.lstsq(X, Y, rcond=None)[0]
    return beta[1 + list(design.columns).index(col)]


def log_cpm(counts):
    """counts: people x genes (all genes for the library size). Returns log1p(CPM)."""
    lib = counts.sum(1, keepdims=True)
    return np.log1p(counts / lib * 1e6)


def spearman_rows(x, Y):
    """Spearman between vector x and each row of Y (ties averaged)."""
    rx = rankdata(x)
    rY = rankdata(Y, axis=1)
    rx = (rx - rx.mean()) / rx.std()
    rY = (rY - rY.mean(1, keepdims=True)) / rY.std(1, keepdims=True)
    return (rY * rx).mean(1)


def sign_agree_rows(x, Y, top=TOP):
    """Share of the `top` genes with the largest |reference effect| (per row of Y) where signs agree."""
    idx = np.argsort(-np.abs(Y), axis=1)[:, :top]
    return (np.sign(np.take_along_axis(Y, idx, 1)) == np.sign(x[idx])).mean(1)


def shuffle_within(people, col, strata, seed=0):
    """Permute `col` among people within each stratum."""
    rng = np.random.default_rng(seed)
    out = people[col].copy()
    for _, ix in people.groupby(strata).groups.items():
        out.loc[ix] = rng.permutation(people.loc[ix, col].values)
    return out


def pseudobulk(X, persons, order):
    """Sum of rows of X per person, in `order`."""
    codes = pd.Categorical(persons, categories=order).codes
    M = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(order), len(codes)))
    return np.asarray((M @ X).todense()) if sp.issparse(X) else M @ X


def person_mean(X, persons, order):
    n = pd.Series(persons).value_counts().reindex(order).values[:, None]
    return pseudobulk(X, persons, order) / n


# ------------------------------------------------------------------ scVI arms
def train_scvi(a, cont=None, smoke=False):
    """Frozen Amendment 15 scVI settings (src/gpu_baselines.run_scvi), seed 0, plus decoder covariates."""
    import scvi
    import torch
    acc = "mps" if not torch.cuda.is_available() and torch.backends.mps.is_available() else "auto"
    scvi.settings.seed = config.SEED
    scvi.model.SCVI.setup_anndata(a, batch_key="dataset", categorical_covariate_keys=["sex"],
                                  continuous_covariate_keys=[cont] if cont else None)
    m = scvi.model.SCVI(a, n_latent=10, n_layers=2, gene_likelihood="nb")
    m.train(max_epochs=1 if smoke else None, early_stopping=not smoke, batch_size=512 if not smoke else 128,
            accelerator=acc)
    return m


def decoded_effect(m, a, hi, lo):
    """Mean over cells of log expression decoded at age `hi` minus at `lo` (same z sample: seed reset)."""
    import scvi
    out = []
    for v in (hi, lo):
        b = a.copy()
        b.obs["age_cov"] = v
        scvi.settings.seed = config.SEED
        out.append(np.log(m.get_normalized_expression(b, library_size=1e4, return_numpy=True) + 1e-8))
    return (out[0] - out[1]).mean(0)


def scvi_arms(a, people, smoke=False, cov_hi_lo=None):
    """a: subsample (raw counts, obs person/dataset/sex). people: person-indexed with columns age (years or 0/1),
    age_shuf, old, sex. Returns {arm: effect per gene}."""
    res, info = {}, {}
    mu, sd = people.age.mean(), people.age.std()
    hi, lo = cov_hi_lo or (AGE_OLD, AGE_YOUNG)
    for arm, col in (("agecov", "age"), ("agecov_shuffled", "age_shuf")):
        t0 = time.time()
        b = a.copy()
        b.obs["age_cov"] = ((b.obs.person.map(people[col]).astype(float) - mu) / sd).values
        m = train_scvi(b, "age_cov", smoke)
        res[arm] = decoded_effect(m, b, (hi - mu) / sd, (lo - mu) / sd)
        info[arm] = {"seconds": time.time() - t0, "epochs": int(m.history["elbo_train"].shape[0])}
        log(arm, round(info[arm]["seconds"]), "s")
    t0 = time.time()
    b = a.copy()
    m = train_scvi(b, None, smoke)
    import scvi
    scvi.settings.seed = config.SEED
    e = m.get_normalized_expression(b, library_size=1e6, transform_batch="OneK1K", return_numpy=True)
    order = list(people.index)
    Y = np.log1p(person_mean(e, b.obs.person.values, order))
    res["scvi"] = ols_coef(Y, people.loc[order, ["female", "old"]], "old")
    info["scvi"] = {"seconds": time.time() - t0, "epochs": int(m.history["elbo_train"].shape[0])}
    log("scvi", round(info["scvi"]["seconds"]), "s")
    return res, info


def people_table(t):
    p = bc.people(t).copy()
    p["person"] = p.person.astype(str)
    p = p.set_index("person")
    p["old"] = (p.age_group == "old").astype(int)
    p["female"] = (p.sex == "female").astype(int)
    p["onek1k"] = (p.dataset == bc.DS1).astype(int)
    p["age_shuf"] = shuffle_within(p.reset_index(), "age", ["dataset", "sex"], seed=config.SEED).values
    return p


def fit(levels, smoke=False):
    for level in levels:
        for dr in bc.DRAWS:
            t = bc.tag(level, dr)
            d = OUT / (t + ("_smoke" if smoke else ""))
            d.mkdir(parents=True, exist_ok=True)
            if all((d / f"{arm}.npy").exists() for arm in ARMS_SCVI):
                log(t, "on disk")
                continue
            a, _ = bc.load_subsample(t, smoke)
            p = people_table(t)
            np.save(d / "genes.npy", a.var_names.values.astype(str))
            log(t, "cells", a.n_obs, "people", len(p))
            res, info = scvi_arms(a, p, smoke)
            for arm, v in res.items():
                np.save(d / f"{arm}.npy", v.astype(np.float64))
            (d / "info.json").write_text(json.dumps(info))
            if smoke:
                return


# ------------------------------------------------------------------ Design A score
def full_counts():
    if bc._FULL is None:
        import anndata as ad
        bc._FULL = ad.read_h5ad(bc.D / "blood_cd8.h5ad")
    return bc._FULL


def all_people(F):
    o = F.obs
    P = o.groupby("person", observed=True).agg(dataset=("dataset", "first"), sex=("sex", "first"),
                                               age=("age", "first"), age_group=("age_group", "first"))
    P.index = P.index.astype(str)
    return P


def reference_people(P, p_sub):
    r = P[(P.dataset == bc.DS1) & P.age_group.isin(["young", "old"]) & ~P.index.isin(p_sub.index)].copy()
    r["old"] = (r.age_group == "old").astype(int)
    r["female"] = (r.sex == "female").astype(int)
    return r


def draw_inputs(t, F, P, cache):
    """Genes, effects of every arm and the reference (point + bootstraps) for one subsample."""
    d = OUT / t
    genes = np.load(d / "genes.npy", allow_pickle=True).astype(str)
    p = people_table(t)
    ref = reference_people(P, p)
    persons = F.obs.person.astype(str).values
    gi = pd.Index(F.var_names).get_indexer(genes)
    assert (gi >= 0).all()
    key = tuple(sorted(ref.index))
    if key not in cache:
        cnt = pseudobulk(F.X[np.isin(persons, ref.index)], persons[np.isin(persons, ref.index)], list(ref.index))
        cache.clear()
        cache[key] = cnt
    rc = cache[key]
    lib = rc.sum(1, keepdims=True)
    cpm = rc[:, gi] / lib * 1e6
    keep = (cpm >= 1).mean(0) >= 0.2
    Yr = np.log1p(cpm[:, keep])
    ref_pt = ols_coef(Yr, ref[["female", "old"]], "old")
    rng = np.random.default_rng(16)
    yi, oi = np.where(ref.old.values == 0)[0], np.where(ref.old.values == 1)[0]
    boots = np.empty((N_REF_BOOT, keep.sum()))
    for b in range(N_REF_BOOT):
        ix = np.concatenate([rng.choice(yi, len(yi)), rng.choice(oi, len(oi))])
        boots[b] = ols_coef(Yr[ix], ref.iloc[ix][["female", "old"]], "old")
    # subsample pseudobulk (all genes for library size)
    sm = np.isin(persons, p.index)
    sc_ = pseudobulk(F.X[sm], persons[sm], list(p.index))
    Ys = np.log1p(sc_[:, gi][:, keep] / sc_.sum(1, keepdims=True) * 1e6)
    eff = {arm: np.load(d / f"{arm}.npy")[keep] for arm in ARMS_SCVI}
    eff["classical"] = ols_coef(Ys, p[["onek1k", "female", "old"]], "old")
    eff["naive"] = ols_coef(Ys, p[["female", "old"]], "old")
    meta = dict(subsample=t, genes=int(keep.sum()), ref_young=len(yi), ref_old=len(oi))
    return eff, ref_pt, boots, meta


def score():
    F = full_counts()
    P = all_people(F)
    cache, per, B, unscorable = {}, [], {}, []
    for level in bc.LEVELS:
        for dr in bc.DRAWS:
            t = bc.tag(level, dr)
            if not all((OUT / t / f"{arm}.npy").exists() for arm in ARMS_SCVI):
                log(t, "scVI arms missing: not scored")
                continue
            eff, ref_pt, boots, meta = draw_inputs(t, F, P, cache)
            if meta["ref_young"] == 0 or meta["ref_old"] == 0:
                log(t, "no reference young or old people left outside the subsample: not estimable", meta)
                unscorable.append(meta)
                continue
            for arm, e in eff.items():
                if np.isnan(e).all():
                    continue
                rho_b, sg_b = spearman_rows(e, boots), sign_agree_rows(e, boots)
                B[(t, arm, "rho")], B[(t, arm, "sign")] = rho_b, sg_b
                per.append(dict(**meta, level=level, draw=dr, arm=arm, spearman=spearman_rows(e, ref_pt[None])[0],
                                sign_top200=sign_agree_rows(e, ref_pt[None])[0],
                                spearman_ci_lo=np.percentile(rho_b, 2.5), spearman_ci_hi=np.percentile(rho_b, 97.5)))
            log("scored", t, meta)
    per = pd.DataFrame(per)
    per.to_csv(TAB / "blood_agecov_per_draw.csv", index=False)
    rng = np.random.default_rng(161)
    rows = []
    for level in bc.LEVELS:
        tags = sorted(per[per.level == level].subsample.unique())
        if not tags:
            continue
        draws = rng.integers(0, len(tags), (N_DRAW_BOOT, len(tags)))
        bix = rng.integers(0, N_REF_BOOT, (N_DRAW_BOOT, len(tags)))

        def agg(arm, stat, base=None):
            v = np.array([[B[(tags[j], arm, stat)][bb] - (B[(tags[j], base, stat)][bb] if base else 0)
                           for j, bb in zip(dj, bi)] for dj, bi in zip(draws, bix)]).mean(1)
            return np.percentile(v, [2.5, 97.5])
        for arm in ARMS:
            q = per[(per.level == level) & (per.arm == arm)]
            if q.empty:
                continue
            r = dict(level=level, arm=NAMES[arm], n_draws=len(q), spearman=q.spearman.mean(),
                     sign_top200=q.sign_top200.mean())
            r["ci_lo"], r["ci_hi"] = agg(arm, "rho")
            r["sign_ci_lo"], r["sign_ci_hi"] = agg(arm, "sign")
            if arm != "classical" and (tags[0], "classical", "rho") in B:
                c = per[(per.level == level) & (per.arm == "classical")].set_index("subsample").spearman
                r["diff_vs_classical"] = (q.set_index("subsample").spearman - c).mean()
                r["diff_ci_lo"], r["diff_ci_hi"] = agg(arm, "rho", "classical")
            rows.append(r)
    tab = pd.DataFrame(rows)
    tab.to_csv(TAB / "blood_agecov.csv", index=False)
    # decision rule 16.8 (strong)
    s = tab[tab.level == "strong"].set_index("arm")
    md = ["# Amendment 16 decision (generated by scripts/blood_agecov.py score)", ""]
    if {"scVI-AgeCov", "scVI-AgeCov, shuffled ages"} <= set(s.index) and \
            s.loc["scVI-AgeCov", "n_draws"] == 5:
        a, sh = s.loc["scVI-AgeCov"], s.loc["scVI-AgeCov, shuffled ages"]
        shuf_zero = sh.ci_lo <= 0 <= sh.ci_hi
        vs = ("better than" if a.diff_ci_lo > 0 else "worse than" if a.diff_ci_hi < 0 else "equal to")
        if not shuf_zero:
            row = ("4: the shuffled control is not near 0: the method is not age-specific; no claim. "
                   f"(Against the classical model, scVI-AgeCov is also {vs} it: CI "
                   f"[{a.diff_ci_lo:+.3f}, {a.diff_ci_hi:+.3f}].)")
        elif a.diff_ci_lo > 0:
            row = ("1: Protecting age inside scVI estimates the age effect better than pseudobulk regression "
                   "under confounding.")
        elif a.diff_ci_hi < 0:
            row = "3: scVI-AgeCov is worse than the classical model (reported as such)."
        else:
            row = ("2: A deep model adds nothing over pseudobulk regression with dataset as a covariate for "
                   "estimating age effects; the classical model is the recommended analysis.")
        md.append(f"**Decision row {row}**")
    else:
        md.append("**Decision: not reached (strong level incomplete).**")
    for lv in sorted({m["subsample"].split("_s")[0] for m in unscorable}):
        md.append(f"\n**{lv}: not estimable.** Every young OneK1K person is in the subsample, so the reference "
                  "(section 16.4) has no young people.")
    md += ["", "| Level | Arm | Spearman [95 % CI] | Minus classical [95 % CI] | Sign agreement, top 200 [95 % CI] |",
           "|---|---|---|---|---|"]
    for r in tab.itertuples():
        dif = f"{r.diff_vs_classical:+.3f} [{r.diff_ci_lo:+.3f}, {r.diff_ci_hi:+.3f}]" \
            if "diff_vs_classical" in tab and pd.notna(r.diff_vs_classical) else "baseline"
        md.append(f"| {r.level} | {r.arm} | {r.spearman:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {dif} | "
                  f"{r.sign_top200:.3f} [{r.sign_ci_lo:.3f}, {r.sign_ci_hi:.3f}] |")
    (TAB / "blood_agecov_decision.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


# ------------------------------------------------------------------ Design B
DESIGNB_SUBSAMPLE = "balanced_s0"   # real age balanced across datasets, so it cannot confound the simulated label


def designb(smoke=False):
    from sklearn.metrics import roc_auc_score

    from src import simulate
    t = DESIGNB_SUBSAMPLE
    a0, _ = bc.load_subsample(t, smoke)
    p0 = people_table(t)
    rows = []
    out = OUT / ("designB" + ("_smoke" if smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    for level in simulate.LEVELS:
        for seed in range(1 if smoke else 3):
            f = out / f"{level}_seed{seed}.json"
            if f.exists():
                rows += json.loads(f.read_text())
                continue
            obs = a0.obs.assign(donor_key=a0.obs.person.astype(str))
            sim = simulate.assign_sim_age(obs, level, control_pool=[], seed=seed)
            is_old = obs.donor_key.map(sim).eq("old").values
            mask = np.ones(a0.n_obs, bool)
            truth = simulate.choose_effect_genes(a0.X, mask, a0.var_names, seed=seed)
            a = a0.copy()
            a.X = simulate.inject_effect(a0.X, mask, is_old, truth, seed=seed)
            p = p0.copy()
            p["old"] = pd.Series(sim).reindex(p.index).eq("old").astype(int).values
            p["age"] = p.old.astype(float)
            p["age_shuf"] = shuffle_within(p.reset_index(), "age", ["dataset", "sex"], seed=seed).values
            log("designB", level, seed, "old people", int(p.old.sum()),
                "old per dataset", p.groupby("dataset").old.mean().round(2).to_dict())
            if p.age.std() == 0:
                raise RuntimeError("no simulated old people")
            res, info = scvi_arms(a, p, smoke, cov_hi_lo=(1.0, 0.0))
            cnt = pseudobulk(a.X, a.obs.person.astype(str).values, list(p.index))
            Ys = log_cpm(cnt)
            res["classical"] = ols_coef(Ys, p[["onek1k", "female", "old"]], "old")
            res["naive"] = ols_coef(Ys, p[["female", "old"]], "old")
            is_eff = truth.lfc.values != 0
            rr = []
            for arm, e in res.items():
                ok = not np.isnan(e).all()
                rr.append(dict(level=level, seed=seed, arm=NAMES[arm],
                               spearman=float(spearman_rows(e, truth.lfc.values[None])[0]) if ok else None,
                               auroc=float(roc_auc_score(is_eff, np.abs(e))) if ok else None,
                               identifiable=ok, seconds=info.get(arm, {}).get("seconds")))
            f.write_text(json.dumps(rr))
            rows += rr
            if smoke:
                break
    df = pd.DataFrame(rows)
    df.to_csv(TAB / ("blood_agecov_designB" + ("_smoke" if smoke else "") + ".csv"), index=False)
    summ = df.groupby(["level", "arm"], sort=False).agg(spearman=("spearman", "mean"), sp_min=("spearman", "min"),
                                                        sp_max=("spearman", "max"), auroc=("auroc", "mean"),
                                                        n_seeds=("seed", "nunique")).reset_index()
    print(summ.round(3).to_string(index=False))
    if not smoke:
        summ.to_csv(TAB / "blood_agecov_designB_summary.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fit", "score", "designb"])
    ap.add_argument("--levels", nargs="+", default=["strong", "partial", "balanced"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    {"fit": lambda: fit(args.levels, args.smoke), "score": score, "designb": lambda: designb(args.smoke)}[args.step]()
