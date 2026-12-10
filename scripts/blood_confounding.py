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
    else:
        raise SystemExit(f"{args.step}: written in a later step")
