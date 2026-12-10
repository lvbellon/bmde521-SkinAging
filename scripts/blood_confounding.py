"""Amendment 15 (pre-registered 2026-12-10, docs/amendment15_preregistration.md): which method keeps age when age and
batch are confounded? Blood CD8 T cells, OneK1K + AIDA, designed confounding levels.

Run (skin-main env, from the repo root):
  python scripts/blood_confounding.py subsample                 # step 1: 3 levels x 5 draws, person lists + CV folds
  python scripts/blood_confounding.py embed --group base|age|cellanova|sccobra [--only <level>_s<draw>] [--smoke]
  python scripts/blood_confounding.py score                     # step 3
  python scripts/blood_confounding.py compare                   # step 4

| Item | Setting (section of the pre-registration) |
|---|---|
| Sizes | section 9: 316 people per level, 158 per dataset, 100 old / 216 young; OneK1K = dataset 1 (old majority) |
| Folds | 10-fold person CV, strata dataset x sex x age group, 5 repeats; repeat 0 is used by the fold-trained methods |
| base | PCA 10 (src/baselines recipe), Harmony on the 10 PCs (seeds 0-2), scVI (seeds 0-2), each dataset alone PCA 50 |
| age | scVI-Age v2 (lambda 10) and its shuffled-age control, retrained per fold (ages of training folds only), seed 0 |
| cellanova | CellANOVA, integrate_key = person, control pool = training-fold young people, retrained per fold, 10 PCs |
| sccobra | scCobra default settings, one run per subsample |
Embeddings: <data>/blood/conf/emb/<level>_s<draw>/<method>[_f<fold>].npy (+ obs_names.npy once per subsample).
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
import scanpy as sc  # noqa: E402

from src import baselines, config  # noqa: E402

D = Path.home() / "bmde521_data" / "blood"
CONF = D / "conf"
EMB = CONF / "emb"
DS1, DS2 = "OneK1K", "AIDA"
LEVELS = {"balanced": 0.5, "partial": 0.75, "strong": 0.9}
N_OLD = {"female": 60, "male": 40}      # old people per sex, all levels (section 9)
N_PER_DS = {"female": 90, "male": 68}   # people per sex per dataset, all levels
DRAWS = range(5)
FOLDS, REPEATS = 10, 5
LAMBDA_AGE = 10


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def tag(level, draw):
    return f"{level}_s{draw}"


# ------------------------------------------------------------------ step 1
def level_counts(level):
    """{(dataset, sex, group): n} for one level."""
    s, out = LEVELS[level], {}
    for sx in N_OLD:
        o1 = int(round(s * N_OLD[sx]))
        o2 = N_OLD[sx] - o1
        out.update({(DS1, sx, "old"): o1, (DS1, sx, "young"): N_PER_DS[sx] - o1,
                    (DS2, sx, "old"): o2, (DS2, sx, "young"): N_PER_DS[sx] - o2})
    return out


def make_folds(people, seed):
    rng = np.random.default_rng(seed)
    strata = people.dataset + "|" + people.sex + "|" + people.age_group
    out = pd.DataFrame(index=people.person)
    for r in range(REPEATS):
        f = pd.Series(0, index=people.person.values)
        for _, idx in people.groupby(strata.values).groups.items():
            ps = rng.permutation(people.loc[idx, "person"].values)
            start = rng.integers(FOLDS)          # spread remainders over folds
            f[ps] = (np.arange(len(ps)) + start) % FOLDS
        out[f"r{r}"] = f.reindex(out.index).values
    return out


def subsample():
    CONF.mkdir(parents=True, exist_ok=True)
    pool = pd.read_csv(D / "blood_people.csv")
    pool = pool[pool.dataset.isin([DS1, DS2]) & pool.age_group.isin(["young", "old"])]
    for level in LEVELS:
        cnt = level_counts(level)
        for draw in DRAWS:
            rng = np.random.default_rng(1000 * list(LEVELS).index(level) + draw)
            parts = []
            for (ds, sx, g), n in cnt.items():
                cand = pool[(pool.dataset == ds) & (pool.sex == sx) & (pool.age_group == g)]
                assert len(cand) >= n, (level, ds, sx, g, n, len(cand))
                parts.append(cand.iloc[rng.choice(len(cand), n, replace=False)])
            p = pd.concat(parts).sort_values("person").reset_index(drop=True)
            folds = make_folds(p, seed=draw)
            p = p.join(folds, on="person")
            p.to_csv(CONF / f"{tag(level, draw)}.csv", index=False)
            log(tag(level, draw), len(p), p.groupby(["dataset", "age_group"]).size().to_dict())


def people(t):
    return pd.read_csv(CONF / f"{t}.csv")


# ------------------------------------------------------------------ step 2
_FULL = None


def load_subsample(t, smoke=False):
    """Raw counts of the subsample's people, 3,000 HVG (seurat_v3, batch = dataset) chosen on the subsample."""
    global _FULL
    if _FULL is None:
        _FULL = ad.read_h5ad(D / "blood_cd8.h5ad")
    p = people(t)
    a = _FULL[_FULL.obs.person.astype(str).isin(p.person.astype(str))].copy()
    if smoke:
        keep = a.obs.groupby("person", observed=True).head(20).index
        a = a[keep].copy()
    sc.pp.filter_genes(a, min_cells=3)
    sc.pp.highly_variable_genes(a, flavor="seurat_v3", n_top_genes=3000, batch_key="dataset")
    a = a[:, a.var.highly_variable].copy()
    a.X = a.X.tocsr()
    for c in ("dataset", "person", "sex", "age_group", "cell_type"):
        a.obs[c] = a.obs[c].astype(str)
    a.obs["dataset"] = a.obs.dataset.astype("category")
    return a, p


def out_dir(t, smoke):
    d = EMB / (t + ("_smoke" if smoke else ""))
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(d, name, z, meta=None):
    np.save(d / f"{name}.npy", np.asarray(z, dtype=np.float32))
    if meta:
        (d / f"{name}.json").write_text(json.dumps(meta, default=str))


def done(d, name):
    return (d / f"{name}.npy").exists()


def embed_base(a, d, smoke):
    from src import gpu_baselines as gb
    b = a.copy()
    sc.pp.normalize_total(b, target_sum=1e4)
    sc.pp.log1p(b)
    if not done(d, "pca_d10"):
        sc.pp.pca(b, n_comps=10, svd_solver="arpack", random_state=config.SEED)
        save(d, "pca_d10", b.obsm["X_pca"])
    pcs = np.load(d / "pca_d10.npy").astype(np.float64)
    for k in range(3):
        if not done(d, f"harmony_s{k}"):
            save(d, f"harmony_s{k}", baselines.harmony(np.ascontiguousarray(pcs), a.obs, seed=config.SEED + k))
    if not done(d, "ref_alone_pca50"):
        z = np.zeros((a.n_obs, 50), np.float32)
        for ds in (DS1, DS2):
            m = (a.obs.dataset == ds).values
            e = b[m].copy()
            sc.pp.pca(e, n_comps=50, svd_solver="arpack", random_state=config.SEED)
            z[m] = e.obsm["X_pca"]
        save(d, "ref_alone_pca50", z)
    for k in range(3):
        if not done(d, f"scvi_s{k}"):
            t0 = time.time()
            z, _ = gb.run_scvi(a, smoke=smoke, seed=config.SEED + k)
            save(d, f"scvi_s{k}", z, {"seconds": time.time() - t0})
    log("base done")


def age_obs(a, p, fold):
    """obs columns scVI-Age needs; split = train only for people outside `fold` (repeat 0)."""
    o = a.obs.copy()
    f = p.set_index("person").r0.astype(int)
    o["donor_key"] = o.person
    o["split"] = np.where(o.person.map(f).values == fold, "test", "train")
    o["age_used"] = o.person.map(p.set_index("person").age).astype(float)
    o["age_label_ok"] = True
    return o


def embed_age(a, p, d, smoke):
    from src import scvi_age
    for fold in range(FOLDS):
        for shuffle in (False, True):
            name = f"scvi_age_v2{'_shuffled' if shuffle else ''}_f{fold}"
            if done(d, name):
                continue
            t0 = time.time()
            b = a.copy()
            b.obs = age_obs(a, p, fold)
            z, _, info = scvi_age.run_scvi_age(b, lambda_age=LAMBDA_AGE, shuffle=shuffle, smoke=smoke,
                                              seed=config.SEED, version="v2")
            save(d, name, z, {**info, "seconds": time.time() - t0})
            log(name, round(time.time() - t0), "s", "age-loss people", info["n_donors_age_loss"])


def embed_cellanova(a, p, d, smoke):
    from src import gpu_baselines as gb
    f = p.set_index("person")
    for fold in range(FOLDS):
        name = f"cellanova_f{fold}"
        if done(d, name):
            continue
        t0 = time.time()
        pool = sorted(f.index[(f.r0 != fold) & (f.age_group == "young")].astype(str))
        b = a.copy()
        b.obs = b.obs[["person"]].copy()
        b.obs["dataset"] = b.obs.person.astype(str)          # integrate_key = person (section 9)
        z, _ = gb.run_cellanova(b, n_pcs=10, smoke=smoke, control_pool=pool)
        save(d, name, z, {"control_pool_people": len(pool), "seconds": time.time() - t0})
        log(name, round(time.time() - t0), "s", "control people", len(pool))


def embed_sccobra(a, d, smoke):
    from src import gpu_baselines as gb
    if done(d, "sccobra"):
        return
    t0 = time.time()
    keep = ~a.var_names.str.startswith(("ERCC", "MT-", "mt-"))   # scCobra drops these itself, then fails on our list
    z = gb.run_sccobra(a[:, keep].copy(), smoke=smoke, outdir=str(d / "sccobra_run"))
    save(d, "sccobra", z, {"seconds": time.time() - t0})
    log("sccobra", round(time.time() - t0), "s")


def embed(group, only=None, smoke=False):
    tags = [only] if only else [tag(lv, dr) for lv in LEVELS for dr in DRAWS]
    for t in tags:
        a, p = load_subsample(t, smoke)
        d = out_dir(t, smoke)
        names = d / "obs_names.npy"
        for _ in range(30):            # two queues may reach the same subsample: write once, atomically
            try:
                if names.exists():
                    assert (np.load(names, allow_pickle=True).astype(str) == a.obs_names.values.astype(str)).all(), "cell order changed"
                else:
                    tmp = d / f"obs_names.{group}.tmp.npy"
                    np.save(tmp, a.obs_names.values.astype(str))
                    a.obs[["person", "dataset", "sex", "age_group", "cell_type"]].to_csv(d / f"obs.{group}.tmp.csv")
                    (d / f"obs.{group}.tmp.csv").replace(d / "obs.csv")
                    tmp.replace(names)
                break
            except (EOFError, ValueError, OSError):
                time.sleep(2)
        log(t, group, "cells", a.n_obs, "genes", a.n_vars, "people", a.obs.person.nunique())
        t0 = time.time()
        {"base": lambda: embed_base(a, d, smoke), "age": lambda: embed_age(a, p, d, smoke),
         "cellanova": lambda: embed_cellanova(a, p, d, smoke), "sccobra": lambda: embed_sccobra(a, d, smoke)}[group]()
        log(t, group, "finished in", round(time.time() - t0), "s")


# ------------------------------------------------------------------ step 3
FAMILIES = {   # family: (members, kind); kind fold = one embedding per CV fold (repeat 0), ref = probe within dataset
    "Each dataset alone (PCA 50)": (["ref_alone_pca50"], "ref"),
    "No integration (PCA)": (["pca_d10"], "plain"),
    "Harmony": (["harmony_s0", "harmony_s1", "harmony_s2"], "plain"),
    "scVI": (["scvi_s0", "scvi_s1", "scvi_s2"], "plain"),
    "scCobra": (["sccobra"], "plain"),
    "CellANOVA": (["cellanova"], "fold"),
    "scVI-Age v2": (["scvi_age_v2"], "fold"),
    "scVI-Age v2, shuffled ages": (["scvi_age_v2_shuffled"], "fold"),
}
SCORES = CONF / "scores"
SEXES = ("female", "male")
N_BOOT = 4000


def subsample_obs(t):
    d = EMB / t
    obs = pd.read_csv(d / "obs.csv", index_col=0)
    assert (obs.index.values.astype(str) == np.load(d / "obs_names.npy", allow_pickle=True).astype(str)).all()
    return obs


def available(t, member, kind):
    d = EMB / t
    return all((d / f"{member}_f{f}.npy").exists() for f in range(FOLDS)) if kind == "fold" \
        else (d / f"{member}.npy").exists()


def oof(t, member, kind, probe, labels=None, repeats=None):
    """Out-of-fold person scores (mean cell probability of 'old'), averaged over CV repeats.
    labels: person -> 'old'/'young' (default: real). Probe trained on the other folds' people, both datasets and
    sexes (kind ref: trained and scored inside each dataset, since the two PCA spaces differ)."""
    from src import metrics
    metrics.set_probe(probe)
    obs, p = subsample_obs(t), people(t).set_index("person")
    lab = p.age_group if labels is None else labels
    persons = obs.person.astype(str).values
    y = (pd.Series(persons).map(lab).values == "old").astype(int)
    reps = repeats if repeats is not None else ([0] if kind == "fold" else list(range(REPEATS)))
    d, out = EMB / t, []
    z_plain = np.load(d / f"{member}.npy") if kind != "fold" else None
    for r in reps:
        fold_of = pd.Series(persons).map(p[f"r{r}"]).values
        s = pd.Series(np.nan, index=p.index.astype(str))
        for f in range(FOLDS):
            z = np.load(d / f"{member}_f{f}.npy") if kind == "fold" else z_plain
            te_all = fold_of == f
            groups = [np.ones(len(obs), bool)] if kind != "ref" else [(obs.dataset == ds).values for ds in (DS1, DS2)]
            for g in groups:
                tr, te = g & ~te_all, g & te_all
                if te.sum() == 0:
                    continue
                pr = metrics._fit_predict(z, y, persons, tr, te, config.SEED)
                m = pd.Series(pr).groupby(persons[te]).mean()
                s[m.index] = m.values
        out.append(s)
    metrics.set_probe("linear")
    return pd.concat(out, axis=1).mean(1)


def cached_oof(t, member, kind, probe):
    SCORES.mkdir(parents=True, exist_ok=True)
    f = SCORES / f"{t}__{member}__{probe}.csv"
    if f.exists():
        return pd.read_csv(f, index_col=0).iloc[:, 0]
    s = oof(t, member, kind, probe)
    s.rename("score").to_csv(f)
    return s


def _auc(o, yv):
    if len(o) == 0 or len(yv) == 0:
        return np.nan
    return (o[:, None] > yv[None, :]).mean() + 0.5 * (o[:, None] == yv[None, :]).mean()


def strata_index(p, sex):
    """{dataset: (old person ids, young person ids)} for one sex."""
    q = p[p.sex == sex]
    return {ds: (q.person[(q.dataset == ds) & (q.age_group == "old")].astype(str).values,
                 q.person[(q.dataset == ds) & (q.age_group == "young")].astype(str).values) for ds in (DS1, DS2)}


def within_auc(s, strata, idx=None):
    """Within-dataset AUC averaged over the two datasets, weights = people of that sex in the dataset."""
    num = den = 0.0
    for ds, (o, yv) in strata.items():
        if idx is not None:
            o, yv = o[idx[ds][0]], yv[idx[ds][1]]
        a = _auc(s.reindex(o).values, s.reindex(yv).values)
        num += (len(o) + len(yv)) * a
        den += len(o) + len(yv)
    return num / den


def ilisi_ari(z, obs):
    from scib_metrics import ilisi_knn
    from scib_metrics.nearest_neighbors import pynndescent
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    z = np.asarray(z, np.float32)
    il = float(ilisi_knn(pynndescent(z, n_neighbors=90, random_state=0), obs.dataset.astype(str).values))
    lab = obs.cell_type.astype(str).values
    k = len(np.unique(lab))
    ari = np.mean([adjusted_rand_score(lab, KMeans(n_clusters=k, n_init=1, random_state=s).fit_predict(z))
                   for s in range(10)])
    return il, float(ari)


def score(n_jobs=4):
    from joblib import Parallel, delayed
    tags = [tag(lv, dr) for lv in LEVELS for dr in DRAWS]
    fams = {f: (m, k) for f, (m, k) in FAMILIES.items() if all(available(t, x, k) for t in tags for x in m)}
    dropped = sorted(set(FAMILIES) - set(fams))
    log("families scored", list(fams), "not available (dropped):", dropped)
    jobs = [(t, m, k, pr) for t in tags for f, (ms, k) in fams.items() for m in ms for pr in ("linear", "knn")]
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(cached_oof)(*j) for j in jobs)
    S = {(t, m, pr): cached_oof(t, m, k, pr) for t, m, k, pr in jobs}
    # trade-off metrics: seed-0 member, fold 0 for fold methods; not for the per-dataset reference
    tm = []
    for t in tags:
        obs = subsample_obs(t)
        for f, (ms, k) in fams.items():
            if k == "ref":
                continue
            z = np.load(EMB / t / (f"{ms[0]}_f0.npy" if k == "fold" else f"{ms[0]}.npy"))
            il, ari = ilisi_ari(z, obs)
            tm.append(dict(subsample=t, level=t.split("_s")[0], family=f, iLISI=il, kmeans_ari_robust=ari))
        log("trade-off metrics", t)
    tm = pd.DataFrame(tm)
    tm.to_csv(config.TABLE_DIR / "blood_conf_tradeoff_runs.csv", index=False)
    # bootstrap: draws, people (within dataset x age group, per sex) and seeds resampled; same draws for every family
    rng = np.random.default_rng(0)
    boot, rows = {}, []
    for level in LEVELS:
        lt = [tag(level, dr) for dr in DRAWS]
        P = {t: people(t) for t in lt}
        for sex in SEXES:
            st = {t: strata_index(P[t], sex) for t in lt}
            for f, (ms, k) in fams.items():
                for pr in ("linear", "knn"):
                    obs_auc = np.mean([within_auc(S[(t, m, pr)], st[t]) for t in lt for m in ms])
                    rows.append(dict(level=level, sex=sex, family=f, probe=pr, n_draws=len(lt), n_members=len(ms),
                                     auc=obs_auc))
            B = {(f, pr): np.empty(N_BOOT) for f in fams for pr in ("linear", "knn")}
            for i in range(N_BOOT):
                dr_i = rng.choice(len(lt), len(lt))
                idx = []
                for j in dr_i:
                    t = lt[j]
                    idx.append((t, {ds: (rng.integers(0, len(o), len(o)), rng.integers(0, len(yv), len(yv)))
                                    for ds, (o, yv) in st[t].items()}))
                for f, (ms, k) in fams.items():
                    mem = rng.integers(0, len(ms), len(idx))
                    for pr in ("linear", "knn"):
                        B[(f, pr)][i] = np.mean([within_auc(S[(t, ms[mm], pr)], st[t], ix)
                                                 for (t, ix), mm in zip(idx, mem)])
            for key, v in B.items():
                boot[(level, sex) + key] = v
            log("bootstrap", level, sex)
    tab = pd.DataFrame(rows)
    tab["ci_lo"] = [np.percentile(boot[(r.level, r.sex, r.family, r.probe)], 2.5) for r in tab.itertuples()]
    tab["ci_hi"] = [np.percentile(boot[(r.level, r.sex, r.family, r.probe)], 97.5) for r in tab.itertuples()]
    agg = tm.groupby(["level", "family"])[["iLISI", "kmeans_ari_robust"]].mean().reset_index()
    tab = tab.merge(agg, on=["level", "family"], how="left")
    ref = agg[agg.family == "scVI"].set_index("level")
    tab["passes_selection_rule"] = [
        (bool(r.iLISI >= ref.loc[r.level, "iLISI"] - 0.02 and r.kmeans_ari_robust >= ref.loc[r.level, "kmeans_ari_robust"] - 0.02)
         if pd.notna(r.iLISI) else np.nan) for r in tab.itertuples()]
    # null at strong: 200 within-sex permutations, linear probe, seed-0 member, draw 0, one CV repeat
    t0, P0 = tag("strong", 0), people(tag("strong", 0))
    st0 = {sx: strata_index(P0, sx) for sx in SEXES}
    prng = np.random.default_rng(2)
    perms = []
    for _ in range(200):
        lab = pd.Series(dtype=object)
        for sx in SEXES:
            q = P0[P0.sex == sx]
            lab = pd.concat([lab, pd.Series(prng.permutation(q.age_group.values), index=q.person.astype(str).values)])
        perms.append(lab)
    for f, (ms, k) in fams.items():
        real = oof(t0, ms[0], k, "linear", repeats=[0])
        nulls = Parallel(n_jobs=n_jobs)(delayed(oof)(t0, ms[0], k, "linear", lab, [0]) for lab in perms)
        for sx in SEXES:
            # the permuted labels define the null groups
            nl = np.array([within_auc(s, strata_index(P0.assign(age_group=P0.person.astype(str).map(lab).values), sx))
                           for s, lab in zip(nulls, perms)])
            ob = within_auc(real, st0[sx])
            r = (tab.level == "strong") & (tab.family == f) & (tab.probe == "linear") & (tab.sex == sx)
            tab.loc[r, "null_mean"] = nl.mean()
            tab.loc[r, "null_obs_draw0_r0"] = ob
            tab.loc[r, "p"] = (1 + (nl >= ob).sum()) / (1 + len(nl))
        log("null", f)
    tab.to_csv(config.TABLE_DIR / "blood_conf.csv", index=False)
    np.savez_compressed(CONF / "boot.npz", **{"|".join(k): v for k, v in boot.items()})
    (CONF / "dropped.json").write_text(json.dumps(dropped))
    pd.set_option("display.width", 250)
    print(tab.round(3).to_string(index=False))


# ------------------------------------------------------------------ step 4
def compare():
    tab = pd.read_csv(config.TABLE_DIR / "blood_conf.csv")
    z = np.load(CONF / "boot.npz")
    boot = {tuple(k.split("|")): z[k] for k in z.files}
    fams = list(tab.family.unique())
    methods = [f for f in fams if f not in ("scVI", "Each dataset alone (PCA 50)")]
    k = len(methods)
    a_bonf = 0.05 / k
    auc = tab.set_index(["level", "sex", "family", "probe"]).auc
    rows = []

    def add(comp, num, level_a, level_b, fa, fb, pr, sx, bonf):
        d = boot[(level_a, sx, fa, pr)] - boot[(level_b, sx, fb, pr)]
        lo, hi = np.percentile(d, [2.5, 97.5])
        blo, bhi = np.percentile(d, [100 * bonf / 2, 100 * (1 - bonf / 2)])
        rows.append(dict(comparison=num, description=comp, probe=pr, sex=sx,
                         diff=auc[(level_a, sx, fa, pr)] - auc[(level_b, sx, fb, pr)], ci_lo=lo, ci_hi=hi,
                         bonf_lo=blo, bonf_hi=bhi, excludes_0=bool(lo > 0 or hi < 0),
                         bonf_excludes_0=bool(blo > 0 or bhi < 0)))
    for pr in ("linear", "knn"):
        for sx in SEXES:
            for f in [x for x in fams if x != "scVI"]:
                add(f"{f} - scVI, strong", 1, "strong", "strong", f, "scVI", pr, sx, a_bonf)
            for f in fams:
                add(f"{f}: strong - balanced", 2, "strong", "balanced", f, f, pr, sx, 0.05)
            if "scVI-Age v2" in fams and "scVI-Age v2, shuffled ages" in fams:
                add("scVI-Age v2 - shuffled ages, strong", 3, "strong", "strong", "scVI-Age v2",
                    "scVI-Age v2, shuffled ages", pr, sx, 0.05)
    dif = pd.DataFrame(rows)
    dif.to_csv(config.TABLE_DIR / "blood_conf_diff.csv", index=False)
    # decision rule (section 7), primary probe = linear
    lin = dif[dif.probe == "linear"]
    sel = tab[(tab.level == "strong") & (tab.probe == "linear")].drop_duplicates("family").set_index("family")
    better, tradeoff = [], []
    for f in methods:
        c = lin[(lin.comparison == 1) & (lin.description == f"{f} - scVI, strong")].set_index("sex")
        if all(c.bonf_lo > 0):
            (better if sel.loc[f, "passes_selection_rule"] is True or sel.loc[f, "passes_selection_rule"] == 1.0
             else tradeoff).append(f)
    c2 = lin[(lin.comparison == 2) & ~lin.description.str.startswith("Each dataset alone")]
    all_loss = bool((c2.ci_hi < 0).all())
    all_zero = bool(((c2.ci_lo <= 0) & (c2.ci_hi >= 0)).all())
    if better:
        outcome = f"Under designed confounding, {', '.join(better)} keep(s) age better than scVI (Gur confirmation run required)."
    elif all_loss:
        outcome = "Integration removes age as confounding grows, and no current method prevents it."
    elif all_zero:
        outcome = ("In blood CD8 cells, age survives integration even at 90/10 confounding; the skin limit is the "
                   "number of people, not the methods.")
    else:
        outcome = ("None of the pre-registered outcomes applies exactly: no method beats scVI, and the change from "
                   "balanced to strong differs between methods (see comparison 2).")
    if tradeoff:
        outcome += f" Trade-off (beats scVI but fails the selection rule): {', '.join(tradeoff)}."
    dropped = json.loads((CONF / "dropped.json").read_text())
    md = ["# Amendment 15 decision (generated by scripts/blood_confounding.py compare)", "",
          f"**Outcome:** {outcome}", "",
          f"Methods compared with scVI: {k}; Bonferroni level per method {a_bonf:.4f} (two-sided CI {100 * (1 - a_bonf):.2f} %).",
          f"Dropped methods: {dropped or 'none'}.", "",
          "| Comparison | Sex | Diff | 95 % CI | Bonferroni CI |", "|---|---|---|---|---|"]
    for r in lin.itertuples():
        md.append(f"| {r.description} | {r.sex} | {r.diff:+.3f} | [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | "
                  f"[{r.bonf_lo:+.3f}, {r.bonf_hi:+.3f}] |")
    (config.TABLE_DIR / "blood_conf_decision.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["subsample", "embed", "score", "compare"])
    ap.add_argument("--group", choices=["base", "age", "cellanova", "sccobra"])
    ap.add_argument("--only")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.step == "subsample":
        subsample()
    elif args.step == "embed":
        embed(args.group, args.only, args.smoke)
    elif args.step == "score":
        score()
    elif args.step == "compare":
        compare()
