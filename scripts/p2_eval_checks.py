"""Phase 2 eval checks E1-E3 (docs/p2_eval_preregistration.md, written before this script ran). 2026-12-15.

| Check | What | Output |
|---|---|---|
| verify | the engine with all multiplicities 1 reproduces the frozen pair outcomes (results/tables/gur_pairs/) | stdout |
| e1 | null on all 119 pairs, 200 within-women permutations, every embedding x probe | p2_null119.csv (+ raw arrays) |
| e2 | adjusted embeddings (residuals on log1p UMI, log person cells, person samples) + covariates-only, E1 null | p2_adjusted.csv |
| e3 | bootstrap of people that RETRAINS the probe in every draw (B = 500), families, paired differences vs scVI | p2_retrain_boot.csv |

Phase 2 only: no result of this script enters the Dec 22 report (user decision 2026-12-15).
Usage: python scripts/p2_eval_checks.py {verify,e1,e2,e3} [--jobs 8]
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from src import config, gur, metrics  # noqa: E402

GUR = "Gur_2022_external"
EMB = config.GUR_EMB
RAW = config.TABLE_DIR / "p2_raw"
MAIN_TABLES = Path.home() / "Documents/McGill/Fall 2026/BMDE521/FinalProject/bmde521-SkinAging/results/tables"
N_PERM, N_BOOT = 200, 500
FAMILIES = {
    "Gur alone (50 PCs)": ["reference_gur_pca50"],
    "Gur alone (10 PCs)": ["reference_gur_pca10"],
    "No integration (PCA)": ["unintegrated_pca_d10"],
    "Harmony": [f"harmony_d10_s{i}" for i in range(3)],
    "CellANOVA": ["cellanova_d10"],
    "scCobra": [f"sccobra_s{i}" for i in range(3)],
    "scVI": [f"scvi_seed{i}" for i in range(10)],
    "scVI-Age v2": ["scvi_age2_la10_ad0"] + [f"scvi_age2_la10_ad0_s{i}" for i in range(1, 10)],
}
ADJ = ["reference_gur_pca50", "reference_gur_pca10", "unintegrated_pca_d10", "harmony_d10_s0", "cellanova_d10",
       "sccobra_s0", "scvi_seed0", "scvi_seed1", "scvi_seed2"]
ADJ_FAMILIES = {"adj: Gur alone (50 PCs)": ["adj:reference_gur_pca50"],
                "adj: scVI": [f"adj:scvi_seed{i}" for i in range(3)],
                "covariates only": ["covariates_only"]}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ data
def load():
    adata = ad.read_h5ad(config.GUR_DATA)
    obs = gur.to_person_level(adata.obs)
    g = obs.dataset.astype(str).values == GUR
    lab = obs[g].drop_duplicates("donor_key").set_index("donor_key")
    grp, sex = lab.age_group.astype(str), lab.sex.astype(str)
    old = np.sort(grp.index[grp == "old"].values)
    young_w = np.sort(grp.index[(grp == "young") & (sex == "female")].values)
    young_m = np.sort(grp.index[(grp == "young") & (sex != "female")].values)
    assert (sex[old] == "female").all() and len(old) == 7 and len(young_w) == 17 and len(young_m) == 6
    yo = np.concatenate([young_w, young_m, old])
    og = obs[g]
    keep = np.isin(og.donor_key.astype(str).values, yo)
    cells = og.index[keep]
    dd = og.donor_key.astype(str).values[keep]
    # technical covariates (no age information)
    person_cells = og.donor_key.astype(str).value_counts()
    person_samples = og.groupby(og.donor_key.astype(str), observed=True).gur_sample.nunique()
    cov = np.column_stack([np.log1p(og.n_counts.astype(float).values[keep]),
                           np.log(person_cells.reindex(dd).values.astype(float)),
                           person_samples.reindex(dd).values.astype(float)])
    embs = {}
    for npc in (50, 10):
        zr, rn = metrics.reference_embeddings(adata, [GUR], n_pcs=npc)[GUR]
        embs[f"reference_gur_pca{npc}"] = pd.DataFrame(zr, index=rn).reindex(cells).values
    names = sorted({m for v in FAMILIES.values() for m in v} - set(embs))
    for m in names:
        z = pd.DataFrame(np.load(EMB / f"{m}.npy"), index=np.load(EMB / f"{m}.obs_names.npy")).reindex(cells).values
        assert not np.isnan(z).any(), m
        embs[m] = z
    for m in ADJ:
        embs[f"adj:{m}"] = residualize(embs[m], cov)
    embs["covariates_only"] = cov
    return dict(dd=dd, old=old, young_w=young_w, young_m=young_m, embs=embs)


def residualize(z, cov):
    X = np.column_stack([np.ones(len(cov)), cov])
    beta, *_ = np.linalg.lstsq(X, z, rcond=None)
    return z - X @ beta


# ------------------------------------------------------------------ engine
class Engine:
    """Leave-pair-out donor AUC with person multiplicities (bootstrap copies). mult = 1 everywhere reproduces
    src.metrics._pair_auc with train = every other young / old person."""

    def __init__(self, z, dd):
        self.z, self.dd = z, dd
        self.people, inv = np.unique(dd, return_inverse=True)
        self.inv = inv
        self.n_cells = np.bincount(inv)
        self.idx = {p: np.where(inv == i)[0] for i, p in enumerate(self.people)}

    def pair(self, young, old_p, is_old, mult):
        """is_old: dict person -> 0/1 label; mult: dict person -> copies (0 = not in the draw)."""
        m = np.array([0.0 if p in (young, old_p) else float(mult.get(p, 0)) for p in self.people])
        lab = np.array([is_old[p] for p in self.people])
        if m[lab == 1].sum() == 0 or m[lab == 0].sum() == 0:
            return np.nan
        w_person = m / self.n_cells
        for c in (0, 1):                      # each copy of a person counts once; both groups count equally
            w_person[lab == c] /= m[lab == c].sum()
        w = w_person[self.inv]
        tr = w > 0
        clf = metrics._fit_weighted(metrics._classifier(), self.z[tr], lab[self.inv][tr], w[tr])
        te = np.concatenate([self.idx[young], self.idx[old_p]])
        p = clf.predict_proba(self.z[te])[:, 1]
        ny = len(self.idx[young])
        return float(p[ny:].mean() > p[:ny].mean())


def labels(D, old_set):
    return {p: int(p in old_set) for p in np.concatenate([D["young_w"], D["young_m"], D["old"]])}


def perm_sets(D):
    rng = np.random.default_rng(config.SEED)
    women = np.concatenate([D["young_w"], D["old"]])
    return [np.sort(rng.choice(women, len(D["old"]), replace=False)) for _ in range(N_PERM)]


def null_task(name, z, probe, D, perms):
    """[observed, null_1..null_200], all 119 pairs each."""
    f = RAW / f"e1__{name.replace(':', '_')}__{probe}.npy"
    if f.exists():
        return name, probe, np.load(f)
    metrics.set_probe(probe)
    E = Engine(z, D["dd"])
    women = np.concatenate([D["young_w"], D["old"]])
    mult = {p: 1 for p in E.people}
    out = []
    for old_set in [D["old"]] + perms:
        yw = np.setdiff1d(women, old_set)
        lab = labels(D, set(old_set))
        out.append(np.mean([E.pair(a, b, lab, mult) for a in yw for b in old_set]))
    out = np.array(out)
    np.save(f, out)
    return name, probe, out


def boot_draws(D):
    rng = np.random.default_rng(config.SEED + 1)
    return [{g: rng.choice(D[g], len(D[g]), replace=True) for g in ("young_w", "young_m", "old")}
            for _ in range(N_BOOT)]


def boot_task(fam, members, probe, D, draws):
    f = RAW / f"e3__{fam.replace(' ', '_').replace(':', '').replace('(', '').replace(')', '')}__{probe}.npy"
    if f.exists():
        return fam, probe, np.load(f)
    metrics.set_probe(probe)
    rng = np.random.default_rng(config.SEED + 2)
    seed_pick = rng.integers(len(members), size=len(draws))       # same picks for every family size
    engines = {}
    lab = labels(D, set(D["old"]))
    out = []
    for b, dr in enumerate(draws):
        m = members[seed_pick[b] % len(members)]
        if m not in engines:
            engines[m] = Engine(D["embs"][m], D["dd"])
        E = engines[m]
        mult = pd.Series(np.concatenate(list(dr.values()))).value_counts().to_dict()
        yw, od = np.unique(dr["young_w"]), np.unique(dr["old"])
        res, wts = [], []
        for a in yw:
            for o in od:
                r = E.pair(a, o, lab, mult)
                if not np.isnan(r):
                    res.append(r)
                    wts.append(mult[a] * mult[o])
        out.append(np.average(res, weights=wts) if res else np.nan)
    out = np.array(out)
    np.save(f, out)
    return fam, probe, out


# ------------------------------------------------------------------ commands
def verify(D):
    E = Engine(D["embs"]["scvi_seed0"], D["dd"])
    metrics.set_probe("linear")
    lab = labels(D, set(D["old"]))
    mult = {p: 1 for p in E.people}
    mine = np.array([[E.pair(a, b, lab, mult) for b in D["old"]] for a in D["young_w"]])
    ref = np.load(MAIN_TABLES / "gur_pairs" / "scvi_seed0__linear.npy")
    log("verify: shape", mine.shape, ref.shape, "mean", mine.mean(), ref.mean(), "agree", (mine == ref).mean())


def e1(D, jobs, names, out_csv, families):
    perms = perm_sets(D)
    t = time.time()
    res = Parallel(n_jobs=jobs, verbose=5)(delayed(null_task)(n, D["embs"][n], p, D, perms)
                                           for n in names for p in ("linear", "knn"))
    log("null done", f"{time.time() - t:.0f}s")
    arr = {(n, p): a for n, p, a in res}
    rows = []
    for fam, members in families.items():
        for p in ("linear", "knn"):
            a = np.mean([arr[(m, p)] for m in members], axis=0)
            obs_, nl = a[0], a[1:]
            rows.append(dict(family=fam, probe=p, n_seeds=len(members), auc=obs_, null_mean=nl.mean(),
                             null_sd=nl.std(), null_q95=np.quantile(nl, 0.95),
                             p=((nl >= obs_ - 1e-12).sum() + 1) / (len(nl) + 1)))
        for m in members if len(members) > 1 else []:
            for p in ("linear", "knn"):
                a = arr[(m, p)]
                rows.append(dict(family=f"{fam} [{m}]", probe=p, n_seeds=1, auc=a[0], null_mean=a[1:].mean(),
                                 null_sd=a[1:].std(), null_q95=np.quantile(a[1:], 0.95),
                                 p=((a[1:] >= a[0] - 1e-12).sum() + 1) / (N_PERM + 1)))
    df = pd.DataFrame(rows)
    df.to_csv(config.TABLE_DIR / out_csv, index=False)
    log("\n" + df[~df.family.str.contains(r"\[")].round(3).to_string())


def e3(D, jobs):
    draws = boot_draws(D)
    fams = {**FAMILIES, **{k: v for k, v in ADJ_FAMILIES.items() if k != "covariates only"}}
    t = time.time()
    res = Parallel(n_jobs=jobs, verbose=5)(delayed(boot_task)(f, m, p, D, draws)
                                           for f, m in fams.items() for p in ("linear", "knn"))
    log("bootstrap done", f"{time.time() - t:.0f}s")
    arr = {(f, p): a for f, p, a in res}
    rows = []
    for (f, p), a in arr.items():
        rows.append(dict(comparison=f, probe=p, mean=np.nanmean(a), ci_low=np.nanquantile(a, 0.025),
                         ci_high=np.nanquantile(a, 0.975), n_valid=int(np.isfinite(a).sum())))
        ref = "adj: scVI" if f.startswith("adj:") else "scVI"
        if f != ref:
            d = a - arr[(ref, p)]
            rows.append(dict(comparison=f"{f} - {ref}", probe=p, mean=np.nanmean(d), ci_low=np.nanquantile(d, 0.025),
                             ci_high=np.nanquantile(d, 0.975), n_valid=int(np.isfinite(d).sum())))
    d = arr[("scVI", "knn")] - arr[("Gur alone (50 PCs)", "knn")]
    da = arr[("adj: scVI", "knn")] - arr[("adj: Gur alone (50 PCs)", "knn")]
    for name, x in (("scVI - Gur alone (50 PCs), unadjusted", d), ("scVI - Gur alone (50 PCs), adjusted", da)):
        rows.append(dict(comparison=name, probe="knn", mean=np.nanmean(x), ci_low=np.nanquantile(x, 0.025),
                         ci_high=np.nanquantile(x, 0.975), n_valid=int(np.isfinite(x).sum())))
    df = pd.DataFrame(rows)
    df.to_csv(config.TABLE_DIR / "p2_retrain_boot.csv", index=False)
    log("\n" + df.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["verify", "e1", "e2", "e3"])
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    D = load()
    log("people:", len(D["young_w"]), "young women,", len(D["young_m"]), "young men,", len(D["old"]), "old;",
        len(D["dd"]), "cells")
    if args.cmd == "verify":
        verify(D)
    elif args.cmd == "e1":
        names = sorted({m for v in FAMILIES.values() for m in v})
        e1(D, args.jobs, names, "p2_null119.csv", FAMILIES)
    elif args.cmd == "e2":
        names = [f"adj:{m}" for m in ADJ] + ["covariates_only"]
        fams = {f"adj: {m}": [f"adj:{m}"] for m in ADJ}
        fams["adj: scVI (seeds 0-2)"] = [f"adj:scvi_seed{i}" for i in range(3)]
        fams["covariates only"] = ["covariates_only"]
        e1(D, args.jobs, names, "p2_adjusted.csv", fams)
    else:
        e3(D, args.jobs)


if __name__ == "__main__":
    main()
