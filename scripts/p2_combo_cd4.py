"""Phase 2 B (docs/p2_combo_cd4_preregistration.md, written before this ran): does CellANOVA's recovery on top of the
scCobra dataset adversary keep more age than the adversary alone in CD4 T cells, as it did in CD8 men (Phase 2 H)?

Same code as Amendment 15 / Phase 2 H, pointed at CD4 data and a separate folder (<data>/blood/conf_cd4/):
| Step | What | Output |
|---|---|---|
| subsample | strong level (90/10), 5 draws, sizes/folds/seeds as Amendment 15, from blood_people_cd4.csv | conf_cd4/strong_s<d>.csv |
| base | scVI seeds 0-2 | conf_cd4/emb/strong_s<d>/scvi_s<k>.npy |
| adv | scCobra-adv (blood_sccobra_ca.run_ca, conditional=False) | .../sccobra_adv.npy |
| cnova | per CV fold: CellANOVA (integrate_key = person, pool = training-fold young), cell states = sccobra_adv | .../cnova_adv_f<k>.npy |
| score | within-dataset AUC per sex, 4,000 bootstraps (seed 23); R1, R2 with Bonferroni over 2 | results/tables/p2_combo_cd4*.csv/.md |

Usage (skin-main env, repo root): python scripts/p2_combo_cd4.py subsample|base|adv|cnova|score [--draws 0 1 ...]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import blood_confounding as bc  # noqa: E402

from src import config  # noqa: E402

CD4 = bc.D / "conf_cd4"
LEVEL = "strong"
FOLD_LIMIT_S = 3600


def point_to_cd4():
    """Redirect blood_confounding's module paths to the CD4 benchmark (also called inside joblib workers)."""
    bc.CONF, bc.EMB, bc.SCORES = CD4, CD4 / "emb", CD4 / "scores"


point_to_cd4()


def subsample():
    CD4.mkdir(parents=True, exist_ok=True)
    pool = pd.read_csv(bc.D / "blood_people_cd4.csv")
    pool = pool[pool.dataset.isin([bc.DS1, bc.DS2]) & pool.age_group.isin(["young", "old"])]
    cnt = bc.level_counts(LEVEL)
    for draw in bc.DRAWS:
        rng = np.random.default_rng(1000 * list(bc.LEVELS).index(LEVEL) + draw)     # Amendment 15 formula
        parts = []
        for (ds, sx, g), n in cnt.items():
            cand = pool[(pool.dataset == ds) & (pool.sex == sx) & (pool.age_group == g)]
            assert len(cand) >= n, (ds, sx, g, n, len(cand))
            parts.append(cand.iloc[rng.choice(len(cand), n, replace=False)])
        p = pd.concat(parts).sort_values("person").reset_index(drop=True)
        p = p.join(bc.make_folds(p, seed=draw), on="person")
        p.to_csv(CD4 / f"{bc.tag(LEVEL, draw)}.csv", index=False)
        bc.log(bc.tag(LEVEL, draw), len(p), p.groupby(["dataset", "age_group"]).size().to_dict())


def load(t):
    import anndata as ad
    if bc._FULL is None:
        bc._FULL = ad.read_h5ad(bc.D / "blood_cd4.h5ad")
    a, p = bc.load_subsample(t)
    d = bc.out_dir(t, False)
    names = d / "obs_names.npy"
    if names.exists():
        assert (np.load(names, allow_pickle=True).astype(str) == a.obs_names.values.astype(str)).all(), "cell order"
    else:
        np.save(names, a.obs_names.values.astype(str))
        a.obs[["person", "dataset", "sex", "age_group", "cell_type"]].to_csv(d / "obs.csv")
    return a, p, d


def base(draws):
    from src import gpu_baselines as gb
    for dr in draws:
        t = bc.tag(LEVEL, dr)
        a, _, d = load(t)
        for k in range(3):
            if not bc.done(d, f"scvi_s{k}"):
                t0 = time.time()
                z, _ = gb.run_scvi(a, seed=config.SEED + k)
                bc.save(d, f"scvi_s{k}", z, {"seconds": time.time() - t0})
                bc.log(t, f"scvi_s{k}", round(time.time() - t0), "s")


def adv(draws):
    import blood_sccobra_ca as a17
    for dr in draws:
        t = bc.tag(LEVEL, dr)
        a, _, d = load(t)
        if bc.done(d, "sccobra_adv"):
            continue
        z, info = a17.run_ca(a, False)
        bc.save(d, "sccobra_adv", z, info)
        bc.log(t, "sccobra_adv", round(info["seconds"]), "s, epochs", info["epochs"],
               "(DEVIATION: > 2 h)" if info["seconds"] > 7200 else "")


def cnova(draws):
    from scipy.sparse.linalg import ArpackError

    from src import gpu_baselines as gb
    for dr in draws:
        t = bc.tag(LEVEL, dr)
        d = bc.out_dir(t, False)
        if not bc.done(d, "sccobra_adv"):
            bc.log(t, "no sccobra_adv yet: skipped")
            continue
        if all(bc.done(d, f"cnova_adv_f{k}") for k in range(bc.FOLDS)):
            continue
        a, p, d = load(t)
        z0 = np.load(d / "sccobra_adv.npy")
        f = p.set_index("person")
        for fold in range(bc.FOLDS):
            name = f"cnova_adv_f{fold}"
            if bc.done(d, name):
                continue
            pool = sorted(f.index[(f.r0 != fold) & (f.age_group == "young")].astype(str))
            b = a.copy()
            b.obs = b.obs[["person"]].copy()
            b.obs["dataset"] = b.obs.person.astype(str)
            t0 = time.time()
            for attempt in range(6):
                if attempt:
                    np.random.seed(attempt)
                try:
                    z, _ = gb.run_cellanova(b, n_pcs=10, control_pool=pool, cell_state=z0)
                    break
                except ArpackError as e:
                    bc.log(t, name, "attempt", attempt, "ArpackError:", str(e)[:60])
            else:
                bc.log(t, name, "FAILED after 6 attempts")
                continue
            sec = time.time() - t0
            bc.save(d, name, z, {"control_pool_people": len(pool), "seconds": sec, "attempt": attempt})
            bc.log(t, name, round(sec), "s, attempt", attempt)
            if sec > FOLD_LIMIT_S:
                raise SystemExit(f"{t}/{name} took {sec:.0f}s > 1 h: arm dropped (pre-registration)")


# ------------------------------------------------------------------ score
FAM = {"scVI": (["scvi_s0", "scvi_s1", "scvi_s2"], "plain"),
       "scCobra-adv": (["sccobra_adv"], "plain"),
       "CellANOVA on scCobra-adv": (["cnova_adv"], "fold")}
X, A, V = "CellANOVA on scCobra-adv", "scCobra-adv", "scVI"
COMPARE = [("R1", f"{X} - {A}"), ("R2", f"{X} - {V}")]


def _oof(*job):
    point_to_cd4()                      # worker processes import blood_confounding afresh
    return bc.cached_oof(*job)


def score(n_jobs=6):
    from joblib import Parallel, delayed
    lt = [bc.tag(LEVEL, dr) for dr in bc.DRAWS if all(bc.available(bc.tag(LEVEL, dr), m, k)
                                                       for ms, k in FAM.values() for m in ms)]
    bc.log("complete draws", lt)
    jobs = [(t, m, k, pr) for t in lt for ms, k in FAM.values() for m in ms for pr in ("linear", "knn")]
    S = dict(zip([(t, m, pr) for t, m, _, pr in jobs], Parallel(n_jobs=n_jobs, verbose=5)(delayed(_oof)(*j) for j in jobs)))
    tm = []
    for t in lt:
        obs = bc.subsample_obs(t)
        for f, (ms, k) in FAM.items():
            il, ari = bc.ilisi_ari(np.load(bc.EMB / t / (f"{ms[0]}_f0.npy" if k == "fold" else f"{ms[0]}.npy")), obs)
            tm.append(dict(subsample=t, family=f, iLISI=il, kmeans_ari_robust=ari))
    tm = pd.DataFrame(tm)
    tm.to_csv(config.TABLE_DIR / "p2_combo_cd4_tradeoff_runs.csv", index=False)
    agg = tm.groupby("family")[["iLISI", "kmeans_ari_robust"]].mean()
    rng = np.random.default_rng(23)
    P = {t: bc.people(t) for t in lt}
    rows, boot = [], {}
    for sex in bc.SEXES:
        st = {t: bc.strata_index(P[t], sex) for t in lt}
        B = {(f, pr): np.empty(bc.N_BOOT) for f in FAM for pr in ("linear", "knn")}
        for i in range(bc.N_BOOT):
            idx = [(lt[j], {ds: (rng.integers(0, len(o), len(o)), rng.integers(0, len(y), len(y)))
                            for ds, (o, y) in st[lt[j]].items()}) for j in rng.choice(len(lt), len(lt))]
            for f, (ms, k) in FAM.items():
                mem = rng.integers(0, len(ms), len(idx))
                for pr in ("linear", "knn"):
                    B[(f, pr)][i] = np.mean([bc.within_auc(S[(t, ms[mm], pr)], st[t], ix) for (t, ix), mm in zip(idx, mem)])
        for f, (ms, k) in FAM.items():
            for pr in ("linear", "knn"):
                boot[(sex, f, pr)] = B[(f, pr)]
                rows.append(dict(sex=sex, probe=pr, family=f, n_draws=len(lt),
                                 auc=np.mean([bc.within_auc(S[(t, m, pr)], st[t]) for t in lt for m in ms]),
                                 ci_lo=np.percentile(B[(f, pr)], 2.5), ci_hi=np.percentile(B[(f, pr)], 97.5),
                                 iLISI=agg.loc[f, "iLISI"], kmeans_ari_robust=agg.loc[f, "kmeans_ari_robust"]))
        bc.log("bootstrap", sex)
    tab = pd.DataFrame(rows)
    tab.to_csv(config.TABLE_DIR / "p2_combo_cd4.csv", index=False)
    bonf, diffs = 0.05 / 2, []
    for sex in bc.SEXES:
        for pr in ("linear", "knn"):
            for cid, name in COMPARE:
                d = boot[(sex, X, pr)] - boot[(sex, A if cid == "R1" else V, pr)]
                obs = (tab.set_index(["sex", "probe", "family"]).auc[(sex, pr, X)]
                       - tab.set_index(["sex", "probe", "family"]).auc[(sex, pr, A if cid == "R1" else V)])
                diffs.append(dict(id=cid, comparison=name, sex=sex, probe=pr, diff=obs,
                                  ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5),
                                  bonf_lo=np.percentile(d, 100 * bonf / 2), bonf_hi=np.percentile(d, 100 * (1 - bonf / 2))))
    dif = pd.DataFrame(diffs)
    dif.to_csv(config.TABLE_DIR / "p2_combo_cd4_diff.csv", index=False)
    r1m = dif[(dif.id == "R1") & (dif.sex == "male") & (dif.probe == "linear")].iloc[0]
    verdict = "REPLICATED" if r1m.bonf_lo > 0 else "NOT REPLICATED"
    md = ["# Phase 2 B: CD4 replication (generated by scripts/p2_combo_cd4.py score)", "",
          f"Pre-registered 2026-12-22 (docs/p2_combo_cd4_preregistration.md). Strong level, draws scored: {len(lt)}/5.", "",
          f"**Pre-registered verdict (R1, men, linear, Bonferroni CI > 0): {verdict}.**", "",
          "| ID | Comparison | Sex | Probe | Diff | 95 % CI | Bonferroni CI |", "|---|---|---|---|---|---|---|"]
    for r in dif.itertuples():
        md.append(f"| {r.id} | {r.comparison} | {r.sex} | {r.probe} | {r.diff:+.3f} | [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | "
                  f"[{r.bonf_lo:+.3f}, {r.bonf_hi:+.3f}] |")
    md += ["", "| Sex | Arm | AUC linear [95 % CI] | iLISI | robust ARI |", "|---|---|---|---|---|"]
    for r in tab[tab.probe == "linear"].itertuples():
        md.append(f"| {r.sex} | {r.family} | {r.auc:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {r.iLISI:.3f} | {r.kmeans_ari_robust:.3f} |")
    (config.TABLE_DIR / "p2_combo_cd4.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["subsample", "base", "adv", "cnova", "score"])
    ap.add_argument("--draws", nargs="+", type=int, default=list(bc.DRAWS))
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    {"subsample": subsample, "base": lambda: base(args.draws), "adv": lambda: adv(args.draws),
     "cnova": lambda: cnova(args.draws), "score": lambda: score(args.jobs)}[args.step]()
