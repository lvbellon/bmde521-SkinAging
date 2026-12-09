"""MrVI on Gur 2022 fibroblasts: local (per-cell) age effects with the PERSON as the sample (2026-12-05).

Why MrVI (Boyeau et al., scvi-tools `scvi.external.MRVI`): it learns, for every cell, a counterfactual cell state in
every sample (person), without seeing age. Age is used only afterwards, so a shuffled-age null needs no retraining.
Our probes suggested ageing is local (kNN strongest); MrVI tests that directly, per cell and per subtype.

| Setting | Value |
|---|---|
| Cells | Gur 2022 healthy fibroblasts with age (Steele atlas, Author == Gur_2022), 15,393 cells |
| Genes | the 2,500 HVG chosen inside Gur for the UNAGI gur run (<data>/unagi/inputs/gur/var.csv), raw counts |
| sample_key | person (53; src/gur.py), NOT the 91 samples |
| labels_key | fibroblast subtype (atlas `cluster_robust`, 12) |
| batch_key | none (one study; a person's samples are not separate batches here) |
| Design `all` | every cell (15,393) |
| Design `balanced` (main) | one sample per person (the largest) and at most 150 cells per person (7,116 cells): the number of samples per person rises with age (Spearman 0.49; old median 3, young 1) and so does the number of cells, so `all` lets "more data" pass as "age" |

Technical covariates (person level; DE design, and their absolute differences regressed out of distances):
`--covariates cells` = log cell count; `--covariates cells_umi` (default, added 2026-12-05) = log cell count + log
median UMI per cell, because sequencing depth also rises with age (Spearman 0.30 in the balanced design).

Analysis (age enters only here; ages are permuted WITHIN SEX across people, because the 7 old people are all women):

| Test | Statistic (per subtype and all cells) | Null |
|---|---|---|
| A. Age structure of cell states | MrVI local person-person distances (averaged per subtype); Spearman of distance (sex mismatch and abs(log cell count difference) regressed out) with abs(age difference) over person pairs | `--n-perm-dist` within-sex permutations of person ages |
| B. Per-cell age effect | MrVI multivariate DE (cell-wise regression of counterfactual shifts on age + sex + log cell count): mean age effect size; share of cells with MrVI padj < 0.05 | `--n-null` within-sex permutations (same trained model; DE re-run with permuted ages) |

Empirical p = (1 + #null >= observed) / (1 + n); BH q over the 12 subtypes.

| Output (results/tables/) | Content |
|---|---|
| mrvi_gur_age_distance.csv | design, seed, subtype, n_cells, rho, null mean / sd, p, q |
| mrvi_gur_age_de.csv | design, seed, subtype, n_cells, mean age effect size and share of significant cells, real and null (mean, sd), p, q |

Usage: python scripts/run_mrvi_gur.py train [--design balanced] [--seed 0] [--epochs 400]
       python scripts/run_mrvi_gur.py analyze [--design balanced] [--seed 0] [--n-null 100] [--n-perm-dist 2000] [--mc 20]
Model: <data>/models/mrvi_gur/<seed dir>/ (`seed<s>` for all, `balanced_seed<s>`); per-cell real age effects in it
(age_effect.csv).
"""
import argparse
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, gur  # noqa: E402

GENES = config.DATA_DIR / "unagi" / "inputs" / "gur" / "var.csv"
MODELS = config.DATA_DIR / "models" / "mrvi_gur"
CACHE = config.PROCESSED_DIR / "mrvi_gur_counts.h5ad"


def load_gur() -> ad.AnnData:
    """Gur fibroblasts, raw counts on the 2,500 Gur HVG, obs: person, sample, age, sex, subtype."""
    if CACHE.exists():
        return ad.read_h5ad(CACHE)
    a = ad.read_h5ad(gur.ATLAS)
    o = a.obs
    age = pd.to_numeric(o.development_stage.astype(str).str.extract(r"(\d+)-year")[0], errors="coerce")
    m = ((o.Author.astype(str) == "Gur_2022") & (o.disease.astype(str) == "normal") & age.notna()).values
    g = a.raw.to_adata()[m].copy()
    g.var_names = pd.Index(a.var.loc[g.var_names, "feature_name"].astype(str).values)
    g.var_names_make_unique()
    genes = pd.read_csv(GENES)["gene"].astype(str)
    missing = set(genes) - set(g.var_names)
    assert not missing, f"{len(missing)} Gur HVG not found"
    g = g[:, genes.values].copy()
    sample = o.donor_id.astype(str).values[m]
    g.obs = pd.DataFrame({
        "sample": sample,
        "person": pd.Series(sample).map(gur.sample_person()).values,
        "age": age.values[m].astype(float),
        "sex": o.sex.astype(str).values[m],
        "subtype": o.cluster_robust.astype(str).values[m],
    }, index=g.obs_names)
    assert g.obs.person.notna().all()
    g.X = g.X.tocsr().astype(np.float32)
    g.write_h5ad(CACHE)
    return g


MAX_CELLS = 150


def load_design(design: str) -> ad.AnnData:
    a = load_gur()
    if design == "balanced":
        o = a.obs
        n = o.groupby(["person", "sample"], observed=True).size().reset_index(name="n")
        keep_sample = set(n.sort_values(["n", "sample"], ascending=[False, True]).drop_duplicates("person")["sample"])
        rng = np.random.default_rng(config.SEED)
        idx = []
        for _, ix in o[o["sample"].isin(keep_sample)].groupby("person", observed=True).indices.items():
            ix = np.asarray(ix)
            idx.extend(rng.choice(ix, min(len(ix), MAX_CELLS), replace=False) if len(ix) > MAX_CELLS else ix)
        sel = o[o["sample"].isin(keep_sample)].index[np.sort(np.array(idx))]
        a = a[sel].copy()
    a.obs["log_cells"] = np.log(a.obs.person.map(a.obs.person.value_counts()).astype(float)).values
    umi = pd.Series(np.asarray(a.X.sum(1)).ravel(), index=a.obs_names).groupby(a.obs.person.values).median()
    a.obs["log_umi"] = np.log(a.obs.person.map(umi).astype(float)).values
    return a


def model_dir(design: str, seed: int) -> Path:
    return MODELS / (f"seed{seed}" if design == "all" else f"{design}_seed{seed}")


def train(seed: int, epochs: int, design: str):
    import scvi
    from scvi.external import MRVI
    scvi.settings.seed = seed
    a = load_design(design)
    print(a, "| people:", a.obs.person.nunique(), "| samples:", a.obs["sample"].nunique(), flush=True)
    MRVI.setup_anndata(a, sample_key="person", labels_key="subtype")
    model = MRVI(a)
    t = time.time()
    model.train(max_epochs=epochs, batch_size=256)
    out = model_dir(design, seed)
    model.save(out, overwrite=True, save_anndata=False)
    hist = {k: v.iloc[:, 0].values for k, v in model.history.items() if len(v)}
    print(time.strftime("%H:%M:%S"), f"trained seed {seed} in {time.time() - t:.0f}s ->", out, flush=True)
    for k in ("elbo_train", "elbo_validation"):
        if k in hist:
            print(k, "first / last:", round(float(hist[k][0]), 1), round(float(hist[k][-1]), 1), flush=True)


def within_sex_perm(people: pd.DataFrame, rng) -> pd.Series:
    """People's ages permuted among people of the same sex (sex is confounded with old age in Gur)."""
    out = people.age.copy()
    for _, idx in people.groupby("sex").groups.items():
        out.loc[idx] = rng.permutation(people.age.loc[idx].values)
    return out


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def emp_p(obs, null):
    return (1 + np.sum(np.asarray(null) >= obs - 1e-12)) / (1 + len(null))


COVARIATES = {"cells": ["log_cells"], "cells_umi": ["log_cells", "log_umi"]}


def analyze(seed: int, n_null: int, n_perm_dist: int, mc: int, design: str, covariates: str = "cells_umi"):
    from scipy.stats import rankdata
    from scvi.external import MRVI
    rng = np.random.default_rng(config.SEED + seed)
    a = load_design(design)
    model = MRVI.load(model_dir(design, seed), adata=a)
    people = a.obs.drop_duplicates("person").set_index("person")[["age", "sex", "log_cells", "log_umi"]].astype({"sex": str})
    subtypes = sorted(a.obs.subtype.unique())
    n_cells = a.obs.subtype.value_counts()

    # A. local person-person distances vs age difference
    d = model.get_local_sample_distances(a, groupby="subtype", keep_cell=False)["subtype"]
    persons = list(d.sample_x.values)
    pa = people.loc[persons, "age"].to_numpy(float)
    ps = people.loc[persons, "sex"].astype(str).to_numpy()
    iu = np.triu_indices(len(persons), 1)
    tech = [people.loc[persons, c].to_numpy(float) for c in COVARIATES[covariates]]
    nuis = np.column_stack([np.ones(len(iu[0])), (ps[:, None] != ps[None, :])[iu].astype(float)]
                           + [np.abs(t[:, None] - t[None, :])[iu] for t in tech])
    mats = {st: d.sel(subtype_name=st).values for st in subtypes}
    w = n_cells.reindex(subtypes).values.astype(float)
    mats["all cells"] = sum(wi * mats[st] for wi, st in zip(w, subtypes)) / w.sum()

    def rho(mat, ages):
        y = mat[iu]
        y = y - nuis @ np.linalg.lstsq(nuis, y, rcond=None)[0]
        x = np.abs(ages[:, None] - ages[None, :])[iu]
        rx, ry = rankdata(x), rankdata(y)
        return np.corrcoef(rx, ry)[0, 1]

    perms = [within_sex_perm(people, rng).loc[persons].values for _ in range(n_perm_dist)]
    rows = []
    for st, mat in mats.items():
        obs = rho(mat, pa)
        null = np.array([rho(mat, pp) for pp in perms])
        rows.append(dict(design=design, covariates=covariates, seed=seed, subtype=st,
                         n_cells=int(n_cells.get(st, len(a))), rho=obs,
                         null_mean=null.mean(), null_sd=null.std(), p=emp_p(obs, null)))
    dist = pd.DataFrame(rows)
    sub = dist.subtype != "all cells"
    dist.loc[sub, "q"] = bh(dist.loc[sub, "p"])
    print(dist.round(3).to_string(index=False), flush=True)

    # B. per-cell age effect (MrVI DE), real vs within-sex permuted ages
    def de_stats(age_by_person):
        a.obs["age_cov"] = a.obs.person.map(age_by_person).astype(float).values
        model.update_sample_info(a)   # MrVI caches per-person covariates
        r = model.differential_expression(a, sample_cov_keys=["age_cov", "sex"] + COVARIATES[covariates], delta=None, mc_samples=mc)
        eff = r.effect_size.sel(covariate="age_cov").values
        sig = r.padj.sel(covariate="age_cov").values < 0.05
        t = pd.DataFrame({"subtype": a.obs.subtype.values, "eff": eff, "sig": sig}, index=a.obs_names)
        per = t.groupby("subtype")[["eff", "sig"]].mean()
        per.loc["all cells"] = t[["eff", "sig"]].mean()
        return per, t

    t0 = time.time()
    real, cells = de_stats(people.age)
    cells.to_csv(model_dir(design, seed) / f"age_effect_{covariates}.csv")
    nulls = []
    for i in range(n_null):
        nulls.append(de_stats(within_sex_perm(people, rng))[0])
        if i == 0 or (i + 1) % 10 == 0:
            print(time.strftime("%H:%M:%S"), f"null {i + 1}/{n_null} ({time.time() - t0:.0f}s)", flush=True)
    rows = []
    for st in real.index:
        ne = np.array([n.at[st, "eff"] for n in nulls])
        ns = np.array([n.at[st, "sig"] for n in nulls])
        rows.append(dict(design=design, covariates=covariates, seed=seed, subtype=st,
                         n_cells=int(n_cells.get(st, len(a))), effect_real=real.at[st, "eff"], effect_null_mean=ne.mean(), effect_null_sd=ne.std(),
                         p_effect=emp_p(real.at[st, "eff"], ne),
                         share_sig_real=real.at[st, "sig"], share_sig_null_mean=ns.mean(),
                         p_share_sig=emp_p(real.at[st, "sig"], ns)))
    de = pd.DataFrame(rows)
    sub = de.subtype != "all cells"
    de.loc[sub, "q_effect"] = bh(de.loc[sub, "p_effect"])
    print(de.round(3).to_string(index=False), flush=True)

    import fcntl
    with open(config.PROCESSED_DIR / ".mrvi_gur.lock", "w") as lock:   # parallel seeds append to the same tables
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, tab in [("mrvi_gur_age_distance", dist), ("mrvi_gur_age_de", de)]:
            f = config.TABLE_DIR / f"{name}.csv"
            old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=tab.columns)
            if len(old):
                if "covariates" not in old:
                    old["covariates"] = "cells"   # runs before 2026-12-05 19:40 used log cell count only
                old = old[~((old["design"] == design) & (old.covariates == covariates) & (old.seed == seed))]
            cols = list(tab.columns)
            pd.concat([old[cols] if len(old) else old, tab]).sort_values(["design", "covariates", "seed"],
                                                                        kind="stable").to_csv(f, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["train", "analyze"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--design", choices=["balanced", "all"], default="balanced")
    ap.add_argument("--covariates", choices=list(COVARIATES), default="cells_umi")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--n-null", type=int, default=100)
    ap.add_argument("--n-perm-dist", type=int, default=2000)
    ap.add_argument("--mc", type=int, default=20)
    args = ap.parse_args()
    if args.step == "train":
        train(args.seed, args.epochs, args.design)
    else:
        analyze(args.seed, args.n_null, args.n_perm_dist, args.mc, args.design, args.covariates)


if __name__ == "__main__":
    main()
